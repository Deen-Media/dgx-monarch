"""Which ``__version__`` a ComfyUI checkout reports, read from comfyui_version.py without importing it.

The reader evaluates top-level assignments to plain names only. Any other
statement that binds ``__version__`` makes the version unreadable (None),
which excuses no missing INT8 format, where reading past it reported the
value an earlier line set while Python would report another.
"""
from __future__ import annotations

import pytest

from dgx_monarch.adapters import int8_linear_layout

READ = [
    ('__version__ = "0.47.0"\n', "0.47.0"),
    ('__version__ = "0.46.0"\n__version__: str = "0.47.0"\n', "0.47.0"),
    ('__version__: str = "0.46.0"\n__version__ = "0.47.0"\n', "0.47.0"),
    ('__version__: str = "0.47.0"\n__version__ = "0.46.0"\n', "0.46.0"),
    ('__version__ = "0.47.0"\n__version__: str = "0.46.0"\n', "0.46.0"),
    ('__version__ = "0.46.0"\nx = __version__ = "0.47.0"\n', "0.47.0"),
    ('__version__ = "0.46.0"\n__version__ = y = "0.47.0"\n', "0.47.0"),
    ('__version__ = "0.47.0"\n__version__: str\n', "0.47.0"),            # an annotation alone binds nothing
    ('"""ComfyUI."""\nimport os\n__version__ = "0.47.0"\nx, y = 1, 2\n', "0.47.0"),
    ('__version__ = "0.46.0"\n__version__: str = compute()\n', None),
    ('__version__: str = "0.46.0"\n__version__ = compute()\n', None),
]
UNREAD = [
    '__version__ = "0.46.0"\n__version__, y = "0.47.0", 1\n',
    '__version__: str = "0.46.0"\nif True:\n    __version__ = "0.47.0"\n',
    '__version__ = "0.46.0"\n[__version__, y] = "0.47.0", 1\n',
    '__version__ = "0.46.0"\n*__version__, = ("0.47.0",)\n',
    '__version__ = "0.46.0"\n__version__ += ".1"\n',
    '__version__ = "0.46.0"\nif True:\n    __version__ = "0.47.0"\n',
    '__version__ = "0.46.0"\ntry:\n    __version__ = "0.47.0"\nexcept Exception:\n    pass\n',
    '__version__ = "0.46.0"\nfor __version__ in ["0.47.0"]:\n    pass\n',
    '__version__ = "0.46.0"\nwith open("x") as __version__:\n    pass\n',
    '__version__ = "0.46.0"\n(__version__ := "0.47.0")\n',
    '__version__ = "0.46.0"\nx = (__version__ := "0.47.0")\n',
    '__version__ = "0.46.0"\nfrom other import __version__\n',
    '__version__ = "0.46.0"\nfrom other import *\n',
    '__version__ = "0.46.0"\nimport other as __version__\n',
    '__version__ = "0.46.0"\ndef __version__():\n    pass\n',
    '__version__ = "0.46.0"\ndef bump():\n    global __version__\n    __version__ = "0.47.0"\nbump()\n',
    '__version__ = "0.47.0"\ndel __version__\n',
]


def _version(tmp_path, text: str) -> str | None:
    (tmp_path / "comfyui_version.py").write_text(text, encoding="utf-8")
    return int8_linear_layout.comfy_checkout_version(tmp_path)


@pytest.mark.parametrize(("text", "version"), READ)
def test_plain_chained_and_annotated_assignments_are_read(tmp_path, text, version):
    assert _version(tmp_path, text) == version


@pytest.mark.parametrize("text", UNREAD)
def test_any_other_binding_of_version_leaves_it_unread(tmp_path, text):
    assert _version(tmp_path, text) is None
