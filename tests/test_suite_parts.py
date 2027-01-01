"""The parts of the CPU suite are the whole suite, and CI runs every one of them.

tools/suite_parts.py decides which test files each part runs, scripts/test_cpu.sh
runs one part, and .github/workflows/ci.yml has a job for each.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
try:
    import suite_parts
finally:
    sys.path.remove(str(ROOT / "tools"))

JOBS = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]
SUITE_JOBS = ("unit", "unit-arm64")


def _count(job: str) -> int:
    return len(JOBS[job]["strategy"]["matrix"]["part"])


COUNTS = sorted({_count(job) for job in SUITE_JOBS})


def test_the_tool_sees_every_file_pytest_collects_by_name(pytestconfig):
    patterns = pytestconfig.getini("python_files")
    assert tuple(patterns) == suite_parts.PATTERNS
    here = sorted(
        (Path(folder) / name).relative_to(ROOT).as_posix()
        for folder, _, names in os.walk(ROOT / "tests") for name in names
        if name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")))
    assert suite_parts.test_files() == here
    assert Path(__file__).relative_to(ROOT).as_posix() in here


@pytest.mark.parametrize("count", COUNTS)
def test_the_parts_ci_uses_are_the_whole_suite_with_every_file_once(count):
    files = suite_parts.test_files()
    parts = suite_parts.split(files, count)
    assert len(parts) == count and all(parts)
    assert Counter(file for part in parts for file in part) == Counter(files)
    assert all(part == sorted(part) for part in parts)


@pytest.mark.parametrize("count", COUNTS)
def test_what_a_part_ignores_is_exactly_what_the_other_parts_run(count, capsys):
    files = suite_parts.test_files()
    for number, mine in enumerate(suite_parts.split(files, count), 1):
        assert suite_parts.main([f"{number}/{count}"]) == 0
        ignored = capsys.readouterr().out.splitlines()
        assert ignored == [f"--ignore={file}" for file in files if file not in mine]


@pytest.mark.parametrize("job", SUITE_JOBS)
def test_ci_runs_every_part_and_hides_no_failure(job):
    strategy = JOBS[job]["strategy"]
    count = _count(job)
    assert strategy["matrix"]["part"] == [f"{number}/{count}" for number in range(1, count + 1)]
    assert set(strategy["matrix"]) == {"python", "part"}, "an exclude or include could drop a part"
    assert strategy["fail-fast"] is False
    assert "if" not in JOBS[job] and "continue-on-error" not in JOBS[job]
    (suite,) = [step for step in JOBS[job]["steps"] if "scripts/test_cpu.sh" in step.get("run", "")]
    assert suite["run"] == "bash scripts/test_cpu.sh ${{ matrix.part }}"
    assert set(suite) == {"name", "run"}


def test_the_required_result_waits_for_the_lint_job_and_every_part_and_never_skips():
    # main requires the two names of this job. GitHub counts a skipped job as
    # passed there, and a job is skipped when one it needs has failed.
    result = JOBS["lint-and-unit"]
    assert result["needs"] == ["lint", "unit"]
    assert result["if"] == "${{ always() }}"
    assert result["strategy"]["matrix"] == {"python": ["3.11", "3.12"]}
    (step,) = result["steps"]
    assert step["env"] == {"LINT": "${{ needs.lint.result }}", "UNIT": "${{ needs.unit.result }}"}
    for lint in ("success", "failure", "cancelled", "skipped"):
        for unit in ("success", "failure", "cancelled", "skipped"):
            done = subprocess.run(["bash", "-e", "-c", step["run"]], capture_output=True, timeout=30,
                                  env={"PATH": os.environ["PATH"], "LINT": lint, "UNIT": unit})
            assert (done.returncode == 0) == (lint == unit == "success"), (lint, unit)


@pytest.mark.parametrize("count", COUNTS)
def test_a_new_test_file_lands_in_one_part_without_an_edit(count):
    new = "tests/test_a_file_nobody_has_written_yet.py"
    parts = suite_parts.split([*suite_parts.test_files(), new], count)
    assert sum(part.count(new) for part in parts) == 1


def test_the_table_of_slow_files_names_files_that_exist():
    gone = sorted(set(suite_parts.SECONDS) - set(suite_parts.test_files()))
    assert not gone, f"take these out of SECONDS in tools/suite_parts.py, or give them their new name: {gone}"


@pytest.fixture
def small_checkout(tmp_path):
    """The real script and tool, over a suite of six small files, one of them in a folder."""
    for name in ("scripts/test_cpu.sh", "tools/suite_parts.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    (tmp_path / "tests" / "deeper").mkdir(parents=True)
    for name in ("test_a", "test_b", "test_c", "d_test", "test_e", "deeper/test_f"):
        (tmp_path / "tests" / f"{name}.py").write_text("def test_one(): pass\ndef test_two(): pass\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    return tmp_path


def _run(checkout: Path, *arguments: str) -> subprocess.CompletedProcess:
    environment = {**os.environ, "DGXM_SKIP_GATES": "1", "DGXM_TEST_PYTHON": sys.executable}
    environment.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(["bash", "scripts/test_cpu.sh", *arguments], cwd=checkout, env=environment,
                          capture_output=True, text=True, timeout=120)


def _tests(output: str) -> list[str]:
    return [line for line in output.splitlines() if "::" in line and " " not in line]


def test_the_script_runs_each_part_and_without_one_the_whole_suite(small_checkout):
    whole = _run(small_checkout, "--collect-only")
    assert whole.returncode == 0, whole.stdout + whole.stderr
    everything = _tests(whole.stdout)
    assert len(everything) == 12 and "suite part" not in whole.stderr
    seen = []
    for number in (1, 2, 3):
        part = _run(small_checkout, f"{number}/3", "--collect-only")
        assert part.returncode == 0, part.stdout + part.stderr
        mine = _tests(part.stdout)
        assert mine == [test for test in everything if test in mine], "the order inside a part changed"
        assert f"suite part {number}/3: 2 of 6 test files" in part.stderr
        seen += mine
    assert sorted(seen) == sorted(everything)


def test_a_failure_in_a_part_fails_that_part_alone(small_checkout):
    (small_checkout / "tests" / "test_b.py").write_text("def test_one(): assert False\n")
    assert sorted(_run(small_checkout, f"{number}/3").returncode for number in (1, 2, 3)) == [0, 0, 1]


@pytest.mark.parametrize("part", ["0/3", "4/3", "1/0", "1/7"])
def test_a_part_that_does_not_exist_runs_nothing_and_fails(small_checkout, part):
    wrong = _run(small_checkout, part)
    assert wrong.returncode != 0 and "error:" in wrong.stderr
    assert "passed" not in wrong.stdout and "CPU battery" not in wrong.stdout
