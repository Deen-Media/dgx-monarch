"""ComfyUI's interrupt flag for tests that run without ComfyUI.

``comfy.model_management`` keeps one flag for the whole process. The call that
reports a Cancel clears the flag first and then raises an exception that is no
``Exception``. ComfyUI's progress bar hook makes that call at every update.
"""
from __future__ import annotations

import sys
import threading
import types


class InterruptProcessingException(BaseException):
    """ComfyUI's class derives from BaseException too."""


class InterruptFlag(types.ModuleType):
    """A stand-in for ``comfy.model_management`` with only its interrupt calls."""

    InterruptProcessingException = InterruptProcessingException

    def __init__(self) -> None:
        super().__init__("comfy.model_management")
        self._pressed = threading.Event()
        # Set once a caller has taken the flag. A test that holds the monitor
        # back until then has the progress bar meet the Cancel first.
        self.taken = threading.Event()
        self.monitor_may_read = threading.Event()
        self.monitor_may_read.set()

    def interrupt_current_processing(self, value: bool = True) -> None:
        self._pressed.set() if value else self._pressed.clear()

    def processing_interrupted(self) -> bool:
        return self.monitor_may_read.is_set() and self._pressed.is_set()

    def throw_exception_if_processing_interrupted(self) -> None:
        if self._pressed.is_set():
            self._pressed.clear()
            self.taken.set()
            self.monitor_may_read.set()
            raise InterruptProcessingException()


def install(monkeypatch) -> InterruptFlag:
    """Put the stand-in where ``import comfy.model_management`` finds it."""
    flag = InterruptFlag()
    package = types.ModuleType("comfy")
    package.model_management = flag  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "comfy", package)
    monkeypatch.setitem(sys.modules, "comfy.model_management", flag)
    return flag
