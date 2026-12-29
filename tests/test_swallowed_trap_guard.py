"""The guard against traps that the code under test swallows, on real calls into a stand-in of it."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.version_info < (3, 12), reason="sys.monitoring came with Python 3.12")

GUARD = Path(__file__).resolve().with_name("swallowed_trap_guard.py")
CODE = '''
    def swallows(step):
        try:
            step()
        except Exception:
            return "fine"

    def turns_it_into_its_own(step):
        try:
            step()
        except Exception as cause:
            raise ValueError("refused") from cause

    def cleans_up_and_passes_it_on(step):
        try:
            step()
        except ValueError:
            return "another type"
        except BaseException as error:
            kept = error
        raise kept
'''
TESTS = '''
    import pytest

    from code import product

    def trap():
        raise AssertionError("must not be reached")

    def other():
        raise RuntimeError("a failure played on purpose")

    def test_swallowed():
        assert product.swallows(trap) == "fine"

    def test_turned_into_the_expected_refusal():
        with pytest.raises(ValueError):
            product.turns_it_into_its_own(trap)

    def test_passed_on_to_the_test():
        with pytest.raises(AssertionError):
            product.cleans_up_and_passes_it_on(trap)

    def test_played_failure():
        assert product.swallows(other) == "fine"

    def test_handled_by_the_test_itself():
        try:
            trap()
        except AssertionError:
            pass
'''


def test_only_a_trap_the_code_under_test_kept_fails_its_test(tmp_path):
    (tmp_path / "src" / "product_code").mkdir(parents=True)
    tests = tmp_path / "tests"
    tests.mkdir()
    (tmp_path / "src" / "product_code" / "product.py").write_text(textwrap.dedent(CODE))
    (tests / GUARD.name).write_text(GUARD.read_text())
    (tests / "conftest.py").write_text(
        "import swallowed_trap_guard\n\n\ndef pytest_configure(config):\n    swallowed_trap_guard.install(config)\n")
    (tests / "test_traps.py").write_text(
        textwrap.dedent(TESTS).replace("from code import product", "from product_code import product"))
    ran = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", "/dev/null",
         "--rootdir", str(tmp_path), "--import-mode=prepend", str(tests)],
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": f"{tmp_path / 'src'}:{tests}", "HOME": str(tmp_path)},
        cwd=tmp_path, capture_output=True, text=True, timeout=120)
    text = ran.stdout + ran.stderr
    assert "2 failed, 3 passed" in text, text
    assert "trap (test_traps.py:7): must not be reached; caught in swallows" in text
    assert "caught in turns_it_into_its_own" in text


def test_this_session_runs_under_the_guard(request):
    import swallowed_trap_guard

    assert request.config.pluginmanager.has_plugin(swallowed_trap_guard.PLUGIN)
