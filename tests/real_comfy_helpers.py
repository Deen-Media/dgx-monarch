"""Import real ComfyUI modules for a CPU test, then put sys.modules back.

The comfy-canary job runs the tests that use it against comfy master and the
newest release (``COMFYUI_DIR`` names the clone); elsewhere they skip when no
ComfyUI is importable.
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from comfy_version_helpers import stock_module
from module_location_helpers import from_checkout

# Optional test override (tests/test_real_comfy_restores_modules.py patches this).
COMFY_DIR: str | None = None
_ABSENT = object()


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy") or name.startswith(("comfy.", "comfy_"))


def snapshot_comfy_parents(modules: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Capture attribute tables of already-loaded comfy modules without calling __getattr__."""
    attrs: dict[str, dict[str, Any]] = {}
    for name, module in modules.items():
        if not _is_comfy_module(name):
            continue
        try:
            attrs[name] = dict(vars(module))
        except TypeError:
            continue
    return attrs


def loaded_comfy_roots(modules: dict[str, Any] | None = None) -> tuple[str, ...]:
    """Return lexical and resolved checkout roots inferred from a loaded ``comfy`` package."""
    table = sys.modules if modules is None else modules
    pkg = table.get("comfy")
    if pkg is None:
        return ()
    roots: list[str] = []
    filename = getattr(pkg, "__file__", None)
    if isinstance(filename, str) and filename:
        for candidate in (
            os.path.abspath(os.path.dirname(os.path.dirname(filename))),
            str(Path(filename).resolve().parents[1]),
        ):
            if candidate not in roots:
                roots.append(candidate)
    pkg_path = getattr(pkg, "__path__", None)
    if pkg_path:
        for entry in pkg_path:
            if isinstance(entry, str) and entry:
                for candidate in (
                    os.path.abspath(os.path.dirname(entry)),
                    str(Path(entry).resolve().parent),
                ):
                    if candidate not in roots:
                        roots.append(candidate)
    return tuple(roots)


def restore_comfy_modules(
    before: dict[str, Any],
    path_before: list[str],
    *comfy_dirs: str | None,
    parent_attrs: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Restore ``sys.modules`` entries (by identity) and ``sys.path`` after ComfyUI imports."""
    roots = [d for d in comfy_dirs if d]
    for extra_root in loaded_comfy_roots():
        if extra_root not in roots:
            roots.append(extra_root)
    gone = [
        name for name, module in list(sys.modules.items())
        if _is_comfy_module(name) or any(from_checkout(module, root) for root in roots)
    ]
    changed = {
        name: sys.modules[name]
        for name in gone
        if name not in before or sys.modules[name] is not before[name]
    }
    for name in gone:
        sys.modules.pop(name, None)
    for name in set(gone) | {n for n in before if _is_comfy_module(n)}:
        if name in before:
            sys.modules[name] = before[name]
    if parent_attrs is not None:
        for name in sorted(changed, key=lambda item: item.count("."), reverse=True):
            if "." not in name:
                continue
            parent_name, attr = name.rsplit(".", 1)
            parent = sys.modules.get(parent_name)
            if parent is None:
                continue
            try:
                parent_vars = vars(parent)
            except TypeError:
                continue
            if parent_vars.get(attr, _ABSENT) is not changed[name]:
                continue
            orig_vars = parent_attrs.get(parent_name)
            if orig_vars is not None and attr in orig_vars:
                parent_vars[attr] = orig_vars[attr]
            else:
                parent_vars.pop(attr, None)
    sys.path[:] = path_before


@contextlib.contextmanager
def real_comfy(label: str, *module_names: str) -> Iterator[tuple]:
    """Import real comfy modules on the CPU path, then put sys.modules back.

    Yields ``comfy.ops`` followed by each named module. Skips where ComfyUI is
    not importable; the comfy-canary job runs these files against comfy master.
    """
    explicit_override = COMFY_DIR is not None
    configured = explicit_override or comfy_dir_configured()
    comfy_path = None if explicit_override else optional_comfy_dir()
    comfy_dir = COMFY_DIR if explicit_override else (str(comfy_path) if comfy_path is not None else None)
    before = dict(sys.modules)
    for name in [n for n in before if _is_comfy_module(n)]:
        sys.modules.pop(name, None)
    path_before, argv_before = list(sys.path), sys.argv
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    try:
        sys.argv = [f"pytest-{label}", "--cpu"]
        try:
            if not configured and not has_comfy_options(comfy_dir):
                pytest.skip("no ComfyUI on sys.path (comfy-canary job covers it)")
            options = importlib.import_module("comfy.options")
            options.enable_args_parsing()
            ops = importlib.import_module("comfy.ops") if configured else pytest.importorskip("comfy.ops")
            modules = tuple(stock_module(name) for name in module_names)
        finally:
            sys.argv = argv_before
        yield (ops, *modules)
    finally:
        restore_comfy_modules(before, path_before, comfy_dir)
