"""Fail a test whose trap went off inside code that catches everything.

Many tests put a stand-in that raises ``AssertionError`` where the code under
test must not go. Where that code stands in a ``try`` with a broad ``except``,
the trap goes off, the handler takes it for an ordinary failure, and the test
stays green: it proves nothing. This guard watches every ``AssertionError``
that a file under tests/ raises. When the last to handle one is the code under
test, the test fails and names the trap and the handler.

It reads Python's own exception events (``sys.monitoring``, Python 3.12 and
later), so no test has to do anything for it. On 3.11 it is off. A stand-in
that plays a failure on purpose raises another type than ``AssertionError``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import CodeType

import pytest

_TESTS = str(Path(__file__).resolve().parent) + "/"
_REPO = str(Path(__file__).resolve().parents[1])
# The code whose handlers count; a test's own handler, or pytest.raises, does not.
UNDER_TEST = tuple(f"{_REPO}/{folder}/" for folder in ("src", "benchmark", "tools"))
PLUGIN = "dgxm-swallowed-trap-guard"
_TOOL = 4  # neither a debugger's, a coverage tool's nor a profiler's id


def _trap(error: BaseException) -> str | None:
    """Where a file under tests/ raised this error, or None when other code did."""
    step = error.__traceback__
    while step is not None and step.tb_next is not None:
        step = step.tb_next
    if step is None or not step.tb_frame.f_code.co_filename.startswith(_TESTS):
        return None
    code = step.tb_frame.f_code
    return f"{code.co_name} ({Path(code.co_filename).name}:{step.tb_lineno})"


class SwallowedTrapGuard:
    """One session's watch. ``held`` lives for one test: what was handled and not raised again, by id.

    It keeps the error itself, or the next exception could take its place in
    memory, and its id, and strike it out.
    """

    def __init__(self) -> None:
        self.held: dict[int, tuple[BaseException, str]] = {}

    def handled(self, code: CodeType, _offset: int, error: BaseException) -> None:
        if type(error) is AssertionError and code.co_filename.startswith(UNDER_TEST):
            trap = _trap(error)
            if trap is not None:
                self.held[id(error)] = error, f"{trap}: {error}; caught in {code.co_qualname}"

    def raised(self, _code: CodeType, _offset: int, error: BaseException) -> None:
        self.held.pop(id(error), None)

    def start(self) -> bool:
        if sys.version_info < (3, 12):
            return False
        watch = sys.monitoring
        try:
            watch.use_tool_id(_TOOL, PLUGIN)
        except ValueError:  # another tool has the id: better no guard than a broken tool
            return False
        events = watch.events
        watch.register_callback(_TOOL, events.EXCEPTION_HANDLED, self.handled)
        watch.register_callback(_TOOL, events.RAISE, self.raised)
        watch.register_callback(_TOOL, events.RERAISE, self.raised)
        watch.set_events(_TOOL, events.EXCEPTION_HANDLED | events.RAISE | events.RERAISE)
        return True

    def stop(self) -> None:
        sys.monitoring.set_events(_TOOL, 0)
        sys.monitoring.free_tool_id(_TOOL)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        self.held.clear()
        result = yield  # a test that fails by itself says more than this guard
        if self.held:
            traps = "\n  ".join(text for _error, text in self.held.values())
            self.held.clear()
            pytest.fail("a trap went off and the code under test swallowed it, so this test proves "
                        f"nothing:\n  {traps}", pytrace=False)
        return result


def install(config) -> None:
    if config.pluginmanager.has_plugin(PLUGIN):
        return
    guard = SwallowedTrapGuard()
    if guard.start():
        config.pluginmanager.register(guard, name=PLUGIN)
        config.add_cleanup(guard.stop)
