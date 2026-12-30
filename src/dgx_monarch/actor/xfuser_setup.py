"""Worker setup's checks of xFuser and yunchang, run before setup changes any state or imports either.

The installed build is fixed for the life of the actor process. Stock 0.7.0
would fail deep in attention setup on an NPU helper released yunchang lacks,
and no render has been checked on any other build, so setup refuses each with
the line that installs stock 0.8.0 (``xfuser_build``). A yunchang that cannot load on
this process's torch would end setup in a bare AttributeError (``yunchang_load``).
"""
from __future__ import annotations

import sys

from .. import xfuser_build, yunchang_load
from ..adapters.base import UnsupportedModelError
from ..refusal import RefusalClass, refusal


def refuse_unsupported_xfuser() -> None:
    """Raise a class P refusal when this process's xFuser is not one this release runs on.

    A build that runs is pinned for the process, so the Gate identity this
    actor reports stays the build it imports after this check.
    """
    version = xfuser_build.installed_version()
    blocked = xfuser_build.setup_refusal(version, sys.executable)
    if blocked is not None:
        raise UnsupportedModelError(refusal(RefusalClass.PHYSICS, (
            f"{blocked} Use xFuser {xfuser_build.STOCK} on that box: while no render runs, "
            f"`{xfuser_build.move_command(sys.executable, version)}`, {xfuser_build.RESTART} "
            f"({xfuser_build.ENTRY}).")))
    xfuser_build.pin_for_process(version)


def refuse_yunchang_that_does_not_load() -> None:
    """Raise a class P refusal when the yunchang here cannot load on this process's torch."""
    fault = yunchang_load.fault(yunchang_load.fields(yunchang_load.setup_reading()))
    if fault is not None:
        raise UnsupportedModelError(refusal(RefusalClass.PHYSICS, (
            f"this Worker's Python ({sys.executable}) {fault}. {yunchang_load.FIX}.")))
