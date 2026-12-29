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

import importlib
import os
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import pytest

from dgx_monarch.adapters import int8_linear_layout

# ComfyUI 0.30.0 added MiniMax H3 (comfy_extras.nodes_minimax_h3). 0.44.0 added its context
# windows, p-h3-image, Sol-H3-VAE and VAE Compute Dtype; 0.45.0 added MiniMax-H3-Image.
# 0.3.44 added SkipLayerGuidanceDiTSimple. 0.47.0 runs a long FLUX stream in pieces and keeps a table
# of pending casts, and 0.48.0 runs the MLP of a long MiniMax H3 stream in pieces. 0.48.0 added Ideogram 4.6, 0.49.0 the seamless
# tiling nodes and the AB3 sampler. OLDEST_SUPPORTED is the floor docs/INSTALL.md states.
H3_RELEASE = (0, 30, 0)
H3_ADDITIONS_RELEASE = (0, 44, 0)
H3_IMAGE_RELEASE = (0, 45, 0)
SLG_RELEASE = (0, 3, 44)
FLUX_PIECES_RELEASE = (0, 47, 0)
PENDING_CASTS_RELEASE = (0, 47, 0)
H3_MLP_PIECES_RELEASE = (0, 48, 0)
IDEOGRAM46_RELEASE = (0, 48, 0)
SEAMLESS_RELEASE = (0, 49, 0)
AB3_RELEASE = (0, 49, 0)
OLDEST_SUPPORTED = (0, 45, 0)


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


def skip_or_fail(comfy_module: Any, missing: str, since: tuple[int, int, int]) -> NoReturn:
    """Skip when this ComfyUI predates ``since``; otherwise fail, naming what is missing."""
    version = comfy_version(comfy_module)
    first = ".".join(map(str, since))
    if version is not None and version < since:
        pytest.skip(f"ComfyUI {'.'.join(map(str, version))} predates {missing} (ComfyUI {first} added it)")
    seen = ".".join(map(str, version)) if version is not None else "of no readable version"
    pytest.fail(f"ComfyUI {seen} lacks {missing}, which every ComfyUI from {first} has: an upstream "
                "rename or removal this test must follow, not a reason to skip")


def fail_if_supported(comfy_module: Any, missing: str) -> NoReturn:
    """Report a stock name that every supported ComfyUI has: only an older one may skip."""
    version = comfy_version(comfy_module)
    if version is not None and version < OLDEST_SUPPORTED:
        pytest.skip(f"ComfyUI {'.'.join(map(str, version))} lacks {missing} and is older than "
                    f"{'.'.join(map(str, OLDEST_SUPPORTED))}, the oldest supported one")
    skip_or_fail(comfy_module, missing, OLDEST_SUPPORTED)


def stock_module(name: str) -> ModuleType:
    """Import a module that every supported ComfyUI has, once ``comfy.options`` is imported.

    ``pytest.importorskip`` would turn a module that ComfyUI moved into a skip.
    """
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name is None or not f"{name}.".startswith(f"{exc.name}."):
            raise
        fail_if_supported(sys.modules["comfy.options"], name)
