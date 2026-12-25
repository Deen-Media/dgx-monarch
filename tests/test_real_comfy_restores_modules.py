"""real_comfy gives back every checkout module that was loaded before it, comfy namespace or not.

A fake ComfyUI checkout provides comfy.options and comfy.ops, so no real
ComfyUI is imported. A module of the checkout outside the comfy namespace
(``execution``) loaded before the context must be the same object after it;
a later test that holds a reference to it would otherwise see a second copy.
"""
from __future__ import annotations

import sys
import types

import real_comfy_helpers


def test_a_preloaded_checkout_module_outside_the_comfy_namespace_survives(tmp_path, monkeypatch):
    checkout = tmp_path / "ComfyUI"
    (checkout / "comfy").mkdir(parents=True)
    (checkout / "comfy" / "__init__.py").write_text("")
    (checkout / "comfy" / "options.py").write_text("def enable_args_parsing():\n    pass\n")
    (checkout / "comfy" / "ops.py").write_text("")
    (checkout / "execution.py").write_text("")
    monkeypatch.setattr(real_comfy_helpers, "COMFY_DIR", str(checkout))
    preloaded = types.ModuleType("execution")
    preloaded.__file__ = str(checkout / "execution.py")
    monkeypatch.setitem(sys.modules, "execution", preloaded)
    for name in [n for n in sys.modules if n == "comfy" or n.startswith("comfy.")]:
        monkeypatch.delitem(sys.modules, name)

    with real_comfy_helpers.real_comfy("probe"):
        pass

    assert sys.modules.get("execution") is preloaded
    assert not [n for n in sys.modules if n == "comfy" or n.startswith("comfy.")]
