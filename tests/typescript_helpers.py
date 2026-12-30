"""Finds a Node that can run Studio's TypeScript modules as they stand in the tree."""
from __future__ import annotations

import functools
import shutil
import subprocess

import pytest


@functools.cache
def _strips_types(node: str) -> bool:
    """Whether this Node loads a ``.ts`` file by itself; an older one prints ``undefined`` or ``false``."""
    answer = subprocess.run([node, "-p", "process.features.typescript"], capture_output=True, text=True, timeout=30)
    return answer.stdout.strip() in {"strip", "transform"}


def typescript_node(purpose: str) -> str:
    """The Node to run, or a skip that says what is missing for ``purpose``."""
    node = shutil.which("node")
    if node is None:
        pytest.skip(f"Node is required to {purpose}")
    if not _strips_types(node):
        pytest.skip(f"A Node that loads TypeScript files by itself (22.18 or newer) is required to {purpose}")
    return node
