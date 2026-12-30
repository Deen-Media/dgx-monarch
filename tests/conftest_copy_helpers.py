"""Give the suite of a child pytest this folder's conftest.py, with the helpers it imports."""
from __future__ import annotations

import ast
import shutil
from pathlib import Path

TESTS = Path(__file__).resolve().parent


def _helpers_imported_by(path: Path) -> list[Path]:
    """The modules of this folder that a file imports, inside its functions too."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names.add(node.module or "")
    return [found for name in sorted(names) if (found := TESTS / f"{name}.py").is_file()]


def copy_conftest(suite: Path) -> None:
    """Copy conftest.py and every module of this folder that it needs into ``suite``."""
    waiting, copied = [TESTS / "conftest.py"], set()
    while waiting:
        path = waiting.pop()
        if path not in copied:
            copied.add(path)
            shutil.copyfile(path, suite / path.name)
            waiting += _helpers_imported_by(path)
