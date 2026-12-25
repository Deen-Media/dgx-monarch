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

import os
import re
from pathlib import Path
from typing import Any, NoReturn

import pytest

from dgx_monarch.adapters import int8_linear_layout

# ComfyUI 0.44.0 added MiniMax H3 (comfy_extras.nodes_minimax_h3), its context windows,
# Sol-H3-VAE, and VAE Compute Dtype; 0.45.0 added MiniMax-H3-Image.
H3_RELEASE = (0, 44, 0)
H3_IMAGE_RELEASE = (0, 45, 0)
SLG_RELEASE = (0, 44, 0)


def parse_version_tuple(raw: str | None) -> tuple[int, int, int] | None:
    """Parse leading ``X.Y.Z`` digits from a version string, or return None."""
    if not isinstance(raw, str):
        return None
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", raw)
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def _comfy_root(comfy_module: Any) -> Path | None:
    module_file = getattr(comfy_module, "__file__", None)
    if not isinstance(module_file, (str, os.PathLike)):
        return None
    path = Path(os.path.abspath(str(module_file)))
    mod_name = getattr(comfy_module, "__name__", None)
    if isinstance(mod_name, str) and (mod_name == "comfy" or mod_name.startswith("comfy.")):
        idx = mod_name.count(".") + (1 if path.name == "__init__.py" else 0)
        return path.parents[idx] if idx < len(path.parents) else None
    return path.parents[1] if len(path.parents) > 1 else None


def comfy_version(comfy_module: Any) -> tuple[int, int, int] | None:
    """The ``__version__`` that ``comfyui_version.py`` beside this ComfyUI states, or None.

    Delegates AST reading to :func:`dgx_monarch.adapters.int8_linear_layout.comfy_checkout_version`
    so plain, chained, and annotated assignments follow last-write semantics and any ambiguous
    rebinding leaves the version unreadable (None).
    """
    root = _comfy_root(comfy_module)
    if root is None:
        return None
    return parse_version_tuple(int8_linear_layout.comfy_checkout_version(root))


def skip_or_fail(comfy_module: Any, missing: str, since: tuple[int, int, int] = H3_RELEASE) -> NoReturn:
    """Skip when this ComfyUI predates ``since``; otherwise fail, naming what is missing."""
    version = comfy_version(comfy_module)
    first = ".".join(map(str, since))
    if version is not None and version < since:
        pytest.skip(f"ComfyUI {'.'.join(map(str, version))} predates {missing} (ComfyUI {first} added it)")
    seen = ".".join(map(str, version)) if version is not None else "of no readable version"
    pytest.fail(f"ComfyUI {seen} lacks {missing}, which every ComfyUI from {first} has: an upstream "
                "rename or removal this test must follow, not a reason to skip")
