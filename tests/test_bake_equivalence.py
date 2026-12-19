"""Runs the bake-equivalence canary wherever comfy is importable: the daily
comfy-canary workflow, or locally with COMFY_DIR (default ~/ComfyUI).
Elsewhere it skips."""
import importlib
import os
import sys

import pytest

from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from real_comfy_helpers import restore_comfy_modules


def test_bake_equivalence_against_comfy():
    def is_comfy_module(name):
        return name == "folder_paths" or name == "comfy" or name.startswith(("comfy.", "comfy_"))

    configured = comfy_dir_configured()
    comfy_path = optional_comfy_dir()
    comfy_dir = str(comfy_path) if comfy_path is not None else None
    before = dict(sys.modules)
    # Import against one coherent real Comfy tree, never a partial stub an
    # earlier unit test installed.
    for name in [n for n in before if is_comfy_module(n)]:
        sys.modules.pop(name, None)
    original_path = list(sys.path)
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    original_argv = sys.argv
    try:
        # comfy.lora imports comfy.cli_args transitively. Arm Comfy's parser
        # and present --cpu before that first import: the canary's main does
        # the same, too late for the importorskip calls below.
        sys.argv = ["pytest-bake-equivalence", "--cpu"]
        if not configured and not has_comfy_options(comfy_path):
            pytest.skip("no ComfyUI on sys.path (canary job covers it)")
        options = importlib.import_module("comfy.options")
        options.enable_args_parsing()
        importlib.import_module("comfy.lora")
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "canary"))
        from bake_equivalence_canary import main

        main()
    finally:
        sys.argv = original_argv
        restore_comfy_modules(before, original_path, comfy_dir)
