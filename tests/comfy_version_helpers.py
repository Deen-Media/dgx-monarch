"""When a real-ComfyUI test may skip for a missing node: only on a ComfyUI older than the one that added it.

A fixture that imports ComfyUI's MiniMax H3 code and finds it missing calls
:func:`skip_or_fail` with the module it did import (``comfy.options``). The
version comes from ``comfyui_version.py`` beside that ``comfy`` package, which
every ComfyUI release writes. Below the release that added the code the test
skips; on that release or a later one, or where no version can be read, the
missing code is a renamed or removed upstream name, so the test fails and says
which. An import that fails on a module other than the one gated is never
routed here: it errors, as any import fault does.
"""
from __future__ import annotations

import ast
import os
import re
from typing import Any, NoReturn

import pytest

# ComfyUI 0.44.0 added MiniMax H3 (comfy_extras.nodes_minimax_h3) and its context windows.
H3_RELEASE = (0, 44, 0)


def comfy_version(comfy_module: Any) -> tuple[int, int, int] | None:
    """The ``__version__`` that ``comfyui_version.py`` beside this ComfyUI states, or None."""
    package = os.path.dirname(os.path.abspath(str(comfy_module.__file__)))
    path = os.path.join(os.path.dirname(package), "comfyui_version.py")
    try:
        with open(path, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
    except (OSError, SyntaxError, ValueError):
        return None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "__version__"
                                                 for target in node.targets)
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            match = re.match(r"(\d+)\.(\d+)\.(\d+)", node.value.value)
            return (int(match[1]), int(match[2]), int(match[3])) if match else None
    return None


def skip_or_fail(comfy_module: Any, missing: str, since: tuple[int, int, int] = H3_RELEASE) -> NoReturn:
    """Skip when this ComfyUI predates ``since``; otherwise fail, naming what is missing."""
    version = comfy_version(comfy_module)
    first = ".".join(map(str, since))
    if version is not None and version < since:
        pytest.skip(f"ComfyUI {'.'.join(map(str, version))} predates {missing} (ComfyUI {first} added it)")
    seen = ".".join(map(str, version)) if version is not None else "of no readable version"
    pytest.fail(f"ComfyUI {seen} lacks {missing}, which every ComfyUI from {first} has: an upstream "
                "rename or removal this test must follow, not a reason to skip")
