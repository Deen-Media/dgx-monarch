"""The fixture that forgets a test's own TUI modules gives the package back the modules it had."""
from __future__ import annotations

import sys
import types

import pytest


@pytest.fixture
def loaded_before(monkeypatch):
    """A module of the TUI package that an earlier test file loaded; its package must name it again afterwards."""
    import dgx_monarch.tui

    module = types.ModuleType("dgx_monarch.tui.loaded_before")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(dgx_monarch.tui, "loaded_before", module, raising=False)
    yield
    assert dgx_monarch.tui.loaded_before is module


def test_a_second_copy_does_not_stay_the_one_the_package_names(loaded_before, forget_modules_imported_here):
    """A test that imports ``dgx_monarch.tui.app`` anew binds its copy to the package, as this one does."""
    import dgx_monarch.tui

    dgx_monarch.tui.loaded_before = types.ModuleType("dgx_monarch.tui.loaded_before")
