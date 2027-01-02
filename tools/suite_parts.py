#!/usr/bin/env python3
"""Divide the CPU test suite into parts that take about the same time.

``scripts/test_cpu.sh 1/5`` runs the first of five parts, and CI runs each
part as its own job. A test file always stays whole in one part. The files go
out slowest first, each to the part with the least time so far; files of equal
time go by name. SECONDS below holds the measured times, and a file without an
entry counts as OTHER_SECONDS. A new test file therefore lands in a part by
itself, and an old table can only make the parts uneven, never lose a file.

The command prints one ``--ignore=`` option for each test file of the other
parts, because pytest still collects all of ``tests/`` in its usual order. A
file this tool does not see is ignored by no part, so every part runs it.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# What pytest collects by default.
PATTERNS = ("test_*.py", "*_test.py")

# Seconds on the hosted CI runners, the mean of an ARM64 and two x64 runs on
# 2027-01-01: about every file of 20 seconds or more. The engine's files and the
# newer ones are read from the times in the job logs, so a few seconds of a
# neighbour may be in them. To measure again, run the suite with --durations=0
# or --junitxml and add up each file's times.
SECONDS: dict[str, int] = {
    "tests/test_engine_streams.py": 365,
    "tests/test_engine_kernels_interpreted.py": 328,
    "tests/test_engine_expert_rows.py": 313,
    "tests/test_worker_proc_id_integration.py": 288,
    "tests/test_engine_expert_groups.py": 153,
    "tests/test_engine_expert_probes.py": 151,
    "tests/test_engine_kernels_compile.py": 120,
    "tests/test_engine_group_table.py": 117,
    "tests/test_engine_published_form.py": 108,
    "tests/test_engine_streams_checked.py": 103,
    "tests/test_setup_services_scripts.py": 82,
    "tests/test_fabric_fixup.py": 81,
    "tests/test_engine_cable.py": 78,
    "tests/test_engine_expert_layout.py": 77,
    "tests/test_setup_services_undo.py": 66,
    "tests/test_cleanup_running_wording.py": 58,
    "tests/test_setup_cli.py": 53,
    "tests/test_setup_env_xfuser.py": 51,
    "tests/test_leak_check.py": 46,
    "tests/test_engine_magi2_clip.py": 45,
    "tests/test_engine_part_picture.py": 45,
    "tests/test_studio_operation_gates.py": 41,
    "tests/test_dual_session_transitions.py": 40,
    "tests/test_engine_turned_heads.py": 40,
    "tests/test_rank_failure.py": 38,
    "tests/test_local_worker_demand.py": 36,
    "tests/test_price_display_bounds.py": 36,
    "tests/test_proc_stop_reports.py": 36,
    "tests/test_worker_io.py": 35,
    "tests/test_worker_process_env.py": 35,
    "tests/test_update_pin_promotion.py": 34,
    "tests/test_comfy_dir_resolution.py": 33,
    "tests/test_engine_cable_faults.py": 33,
    "tests/test_engine_kernel_bench.py": 33,
    "tests/test_restart_reattach.py": 33,
    "tests/test_protected_test_inventory.py": 32,
    "tests/test_studio_update_controller.py": 32,
    "tests/test_engine_loop.py": 31,
    "tests/test_exit_entry_hold.py": 30,
    "tests/test_shared_scale_agreement.py": 29,
    "tests/test_engine_magi2_plans.py": 28,
    "tests/test_update_unit_proof.py": 28,
    "tests/test_failure_cleanup.py": 27,
    "tests/test_rank_exit_scan.py": 27,
    "tests/test_public_docs.py": 25,
    "tests/test_update_release_manager.py": 25,
    "tests/test_engine_magi2_rows.py": 24,
    "tests/test_studio_collision_origin.py": 24,
    "tests/test_cancel_landing.py": 23,
    "tests/test_comfy_driver_launcher.py": 23,
    "tests/test_comfy_version_helpers.py": 23,
    "tests/test_engine_formats_fetch.py": 23,
    "tests/test_engine_formats_fuzz.py": 23,
    "tests/test_engine_rig_guard.py": 23,
    "tests/test_protected_test_module_hooks.py": 23,
    "tests/test_engine_contract.py": 22,
    "tests/test_ernie_uly_exact.py": 22,
    "tests/test_exit_sends_nothing.py": 22,
    "tests/test_occupancy_otlp.py": 22,
    "tests/test_pipeline.py": 22,
    "tests/test_setup_rsync_lock.py": 22,
    "tests/test_canary_path_filter.py": 21,
    "tests/test_engine_magi2_source.py": 21,
    "tests/test_qwen_text_projections.py": 21,
    "tests/test_setup_probe.py": 21,
    "tests/test_accuracy_waivers.py": 20,
    "tests/test_cancel_agreement_groups.py": 20,
    "tests/test_engine_forecast.py": 20,
    "tests/test_engine_magi2_network.py": 20,
    "tests/test_shared_render_price.py": 20,
    "tests/test_stop_future_contract.py": 20,
    "tests/test_studio_workflows.py": 20,
}
# The others take 2.2 seconds on average.
OTHER_SECONDS = 2


def test_files(root: Path = ROOT) -> list[str]:
    """Every test file under ``tests/``, as a path from the checkout root, by name."""
    return sorted({path.relative_to(root).as_posix() for pattern in PATTERNS for path in (root / "tests").rglob(pattern)})


def seconds(file: str) -> int:
    return SECONDS.get(file, OTHER_SECONDS)


def split(files: Sequence[str], count: int) -> list[list[str]]:
    """The files of each of ``count`` parts, by name inside a part."""
    parts: list[list[str]] = [[] for _ in range(count)]
    totals = [0] * count
    for file in sorted(files, key=lambda name: (-seconds(name), name)):
        lightest = totals.index(min(totals))
        parts[lightest].append(file)
        totals[lightest] += seconds(file)
    return [sorted(part) for part in parts]


def parse_part(text: str) -> tuple[int, int]:
    """``"2/5"`` as (2, 5)."""
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", text)
    if match is None or int(match[1]) > int(match[2]):
        raise argparse.ArgumentTypeError(f"{text!r} names no part; write one like 1/5, from 1/5 to 5/5")
    return int(match[1]), int(match[2])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the pytest options that run one part of the CPU test suite.")
    parser.add_argument("part", type=parse_part, help="the part and the number of parts, such as 1/5")
    parser.add_argument("--files", action="store_true", help="print the part's own test files instead")
    args = parser.parse_args(argv)
    number, count = args.part
    files = test_files()
    if count > len(files):
        parser.error(f"{len(files)} test file(s) cannot fill {count} parts")
    mine = split(files, count)[number - 1]
    print(f"suite part {number}/{count}: {len(mine)} of {len(files)} test files, "
          f"about {sum(map(seconds, mine)) // 60} minutes on a CI runner", file=sys.stderr)
    if args.files:
        print("\n".join(mine))
    else:
        kept = set(mine)
        print("\n".join(f"--ignore={file}" for file in files if file not in kept))
    return 0


if __name__ == "__main__":
    sys.exit(main())
