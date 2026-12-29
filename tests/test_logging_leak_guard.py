"""Exercise conftest's logging guard through a child pytest run.

The child project's conftest is the guard block, cut out between its marker
comments, after the imports it needs. Each leaking test must be failed by name
with what it changed, the guard must put the state back before the next test,
and a test or fixture that restores what it changed, or a node-pack logger
configured for the first time, must pass.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

CONFTEST = Path(__file__).resolve().with_name("conftest.py")
START = "# --- logging guard"
END = "# --- end logging guard"

PRELUDE = "import logging\n\nimport pytest\n"

TESTS = {
    "test_a_leaks.py": '''
        import logging


        def test_raises_a_pack_level():
            logging.getLogger("dgx_monarch.probe").setLevel(logging.WARNING)


        def test_the_level_is_back():
            assert logging.getLogger("dgx_monarch.probe").level == logging.NOTSET
    ''',
    "test_b_disable.py": '''
        import logging


        def test_disables_logging():
            logging.disable(logging.CRITICAL)


        def test_logging_is_on_again():
            assert logging.root.manager.disable == 0
    ''',
    "test_c_root_handler.py": '''
        import logging


        def test_leaves_a_root_handler():
            logging.root.addHandler(logging.NullHandler())


        def test_the_handler_is_gone():
            # pytest's own live-log handler subclasses NullHandler, so the type is exact.
            assert not [h for h in logging.root.handlers if type(h) is logging.NullHandler]
    ''',
    "test_d_clean.py": '''
        import logging

        import pytest


        @pytest.fixture(scope="module")
        def held_level():
            logger = logging.getLogger("dgx_monarch.held")
            logger.setLevel(logging.ERROR)
            yield logger
            logger.setLevel(logging.NOTSET)


        def test_restores_what_it_changed():
            logger = logging.getLogger("dgx_monarch.restored")
            logger.setLevel(logging.DEBUG)
            try:
                pass
            finally:
                logger.setLevel(logging.NOTSET)


        def test_caplog_changes_are_its_own(caplog):
            caplog.set_level(logging.DEBUG)
            caplog.set_level(logging.DEBUG, logger="dgx_monarch.caplogged")
            logging.getLogger("dgx_monarch.caplogged").debug("seen")
            assert "seen" in caplog.text


        def test_a_first_configuration_is_the_packs_own():
            logger = logging.getLogger("dgx_monarch.configured_here")
            logger.addHandler(logging.StreamHandler())
            logger.setLevel(logging.INFO)
            logger.propagate = False
            logger._dgxm_configured = True


        def test_a_wider_fixture_holds_its_level(held_level):
            assert held_level.level == logging.ERROR


        def test_it_still_holds_it(held_level):
            assert held_level.level == logging.ERROR
    ''',
    "test_e_fixture_leak.py": '''
        import logging

        import pytest


        @pytest.fixture(scope="module")
        def never_restored():
            logging.getLogger("dgx_monarch.kept").propagate = False
            yield


        def test_uses_a_fixture_that_never_restores(never_restored):
            pass


        def test_the_fixture_ends_here(never_restored):
            assert logging.getLogger("dgx_monarch.kept").propagate is False
    ''',
    "test_f_after_the_fixture.py": '''
        import logging


        def test_the_fixtures_change_is_back():
            assert logging.getLogger("dgx_monarch.kept").propagate is True
    ''',
    # A module that configures its logger at import, as log.get_logger does.
    "late_pack.py": '''
        import logging

        log = logging.getLogger("dgx_monarch.late")
        if not getattr(log, "_dgxm_configured", False):
            log.addHandler(logging.StreamHandler())
            log.setLevel(logging.INFO)
            log.propagate = False
            log._dgxm_configured = True
    ''',
    "test_g_late_import.py": '''
        import logging


        def test_a_caplog_level_set_before_the_first_import(caplog):
            # caplog hands back the NOTSET it found, after the import set INFO.
            caplog.set_level(logging.DEBUG, logger="dgx_monarch.late")
            import late_pack  # noqa: F401


        def test_the_package_logger_stays_configured():
            logger = logging.getLogger("dgx_monarch.late")
            assert getattr(logger, "_dgxm_configured", False) is True
            # pytest's own capture handlers ride along during the call; the package's is one.
            own = [h for h in logger.handlers if type(h).__module__ == "logging"]
            assert logger.propagate is False and len(own) == 1
    ''',
    "test_h_handler_mutation.py": '''
        import logging

        import pytest


        class _ListHandler(logging.Handler):
            def __init__(self):
                super().__init__()
                self.records = []

            def emit(self, record):
                self.records.append(self.format(record))


        class _TagFilter(logging.Filter):
            def __init__(self, tag):
                super().__init__()
                self.tag = tag

            def filter(self, record):
                tags = getattr(record, "tags", "")
                record.tags = f"{tags},{self.tag}" if tags else self.tag
                return True


        _SHARED_HANDLER = _ListHandler()
        _ORIG_FMT = logging.Formatter("%(levelname)s:%(tags)s:%(message)s")
        _FILTER_A = _TagFilter("a")
        _FILTER_B = _TagFilter("b")
        _SHARED_HANDLER.setLevel(logging.INFO)
        _SHARED_HANDLER.setFormatter(_ORIG_FMT)
        _SHARED_HANDLER.addFilter(_FILTER_A)
        _SHARED_HANDLER.addFilter(_FILTER_B)
        for _name in ("dgx_monarch.shared_a", "dgx_monarch.shared_b"):
            _log = logging.getLogger(_name)
            _log.setLevel(logging.DEBUG)
            _log.propagate = False
            _log.addHandler(_SHARED_HANDLER)


        def test_mutates_existing_handler_level_formatter_and_filter_order():
            _SHARED_HANDLER.setLevel(logging.ERROR)
            _SHARED_HANDLER.setFormatter(logging.Formatter("%(message)s"))
            _SHARED_HANDLER.filters[:] = [_FILTER_B, _FILTER_A]


        def test_existing_handler_identity_and_settings_are_restored():
            for name in ("dgx_monarch.shared_a", "dgx_monarch.shared_b"):
                logger = logging.getLogger(name)
                own = [h for h in logger.handlers if not type(h).__module__.startswith("_pytest.")]
                assert own == [_SHARED_HANDLER]
                assert own[0] is _SHARED_HANDLER
            assert _SHARED_HANDLER.level == logging.INFO
            assert _SHARED_HANDLER.formatter is _ORIG_FMT
            assert _SHARED_HANDLER.filters == [_FILTER_A, _FILTER_B]
            _SHARED_HANDLER.records.clear()
            logging.getLogger("dgx_monarch.shared_a").debug("suppressed")
            logging.getLogger("dgx_monarch.shared_a").info("from-a")
            logging.getLogger("dgx_monarch.shared_b").info("from-b")
            assert _SHARED_HANDLER.records == ["INFO:a,b:from-a", "INFO:a,b:from-b"]


        @pytest.mark.xfail(reason="expected body failure, not logging leak")
        def test_xfail_with_handler_mutation_stays_failed():
            _SHARED_HANDLER.setLevel(logging.CRITICAL)
            assert False
    ''',
}


def _guard_block() -> str:
    source = CONFTEST.read_text(encoding="utf-8")
    start, end = source.index(START), source.index(END)
    assert start < end
    return source[start:end]


def _run(root: Path, tests: dict[str, str] = TESTS, hooks: str = "") -> tuple[str, int]:
    """The child run's output and exit status; ``hooks`` ends its conftest."""
    suite = root / "tests"
    suite.mkdir(parents=True)
    (root / "pyproject.toml").write_text('[tool.pytest.ini_options]\ntestpaths = ["tests"]\n',
                                         encoding="utf-8")
    (suite / "conftest.py").write_text(PRELUDE + "\n" + _guard_block() + textwrap.dedent(hooks),
                                       encoding="utf-8")
    for name, body in tests.items():
        (suite / name).write_text(textwrap.dedent(body), encoding="utf-8")
    env = {name: value for name, value in os.environ.items()
           if name not in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONPATH")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly"],
        cwd=root, env=env, text=True, capture_output=True, timeout=120, check=False,
    )
    return completed.stdout + completed.stderr, completed.returncode


def test_each_leak_is_named_and_put_back_and_clean_tests_pass(tmp_path):
    out, _status = _run(tmp_path / "project")
    assert "ERROR tests/test_a_leaks.py::test_raises_a_pack_level" in out
    assert ("dgx_monarch.probe: level NOTSET, disabled False, propagate True, handlers [none] "
            "-> level WARNING") in out
    assert "ERROR tests/test_b_disable.py::test_disables_logging" in out
    assert "logging.disable: off -> CRITICAL" in out
    assert "ERROR tests/test_c_root_handler.py::test_leaves_a_root_handler" in out
    assert "handlers [NullHandler]" in out
    # The module fixture that never restores is named at its module's last test.
    assert "ERROR tests/test_e_fixture_leak.py::test_the_fixture_ends_here" in out
    assert ("the module-scoped fixture 'never_restored' finished here without putting it back"
            in out)
    assert ("If a library adds a handler to the root logger when it is first imported, "
            "the test named is the one that imported it first") in out
    assert "ERROR tests/test_h_handler_mutation.py::test_mutates_existing_handler_level_formatter_and_filter_order" in out
    assert "ERROR tests/test_h_handler_mutation.py::test_xfail_with_handler_mutation_stays_failed" in out
    # Shared handler attached to two loggers is captured and reported once per leak.
    assert "short test summary info" in out
    detail = out.split("short test summary info", 1)[0]
    assert detail.count("handler _ListHandler:") == 2
    assert "test_existing_handler_identity_and_settings_are_restored" not in out
    # Every test that reads the state after a leak passes: the guard put it back,
    # and left a logger the package configured during a test as it was configured.
    assert "FAILED" not in out
    assert "test_g_late_import.py" not in out.split("short test summary info")[-1]
    assert "6 errors" in out and "18 passed" in out and "1 xfailed" in out
    assert "test_d_clean.py" not in out.split("short test summary info")[-1]
    assert "logging guard: the session ends" not in out


def test_a_change_made_outside_every_test_fails_the_session(tmp_path):
    """No test can be named for it, so the run itself ends as failed, with the change printed."""
    passing = {"test_passes.py": "def test_passes():\n    pass\n"}
    out, status = _run(tmp_path / "clean", passing)
    assert status == 0 and "1 passed" in out, out
    out, status = _run(tmp_path / "changed", passing, hooks='''

        def pytest_runtest_logfinish(nodeid, location):
            logging.getLogger("dgx_monarch.between_tests").setLevel(logging.ERROR)
    ''')
    assert "1 passed in" in out, out  # no test and no teardown is blamed
    assert "logging guard: the session ends with process-wide logging changed outside every test" in out
    assert "dgx_monarch.between_tests: " in out and "-> level ERROR" in out
    assert status == 1, out
