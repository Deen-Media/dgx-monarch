"""The steps of ComfyUI's own start that a Worker has to take itself.

A Worker imports ComfyUI's code and never runs its ``main.py``. Two steps there
decide what a render finds, so the bootstrap repeats them with ComfyUI's own
functions: ``main.apply_custom_paths`` adds the folders of
``extra_model_paths.yaml`` and the model folders under ``output``, and
``nodes.init_external_custom_nodes`` puts the ``comfy`` folder on ``sys.path``
before the first custom pack. ``main.py`` itself is not imported: it parses
flags, opens a database and patches the process.

ComfyUI's start flags stay out of reach. A Worker is another process, often on
another host, and it does not see the driver's command line.
"""
from __future__ import annotations

import os
import sys

from ..log import get_logger
from ..transfer_utils import failure_summary, failure_text, safe_call

log = get_logger(__name__)

EXTRA_PATHS_FILE = "extra_model_paths.yaml"
# main.apply_custom_paths: where ComfyUI's save nodes put models, in its order.
OUTPUT_MODEL_FOLDERS = ("checkpoints", "clip", "vae", "diffusion_models", "loras")


def require_checkout(comfy_dir: str) -> None:
    """Refuse a folder that holds no ComfyUI, before anything is imported from it."""
    if not os.path.isdir(comfy_dir) or not os.path.isfile(os.path.join(comfy_dir, "comfy", "sd.py")):
        raise FileNotFoundError(
            f"ComfyUI not found at {comfy_dir!r} on this host. Every worker host needs a ComfyUI "
            "checkout at the same path (or set hosts[].comfy_dir in cluster.toml)."
        )


def add_model_folders(comfy_dir: str) -> None:
    """Search the folders this host's ComfyUI searches, in ComfyUI's order.

    The yaml is read by ComfyUI's own loader, so relative paths, ``is_default``
    and a ``custom_nodes`` entry mean what they mean in ComfyUI. A file ComfyUI
    cannot read stops ComfyUI's start, so it stops the Worker's too: a Worker
    that went on without it would call a model missing that is there.
    """
    import folder_paths

    # ComfyUI looks beside its real main.py, also where the checkout is a link.
    root = os.path.dirname(os.path.realpath(os.path.join(comfy_dir, "main.py")))
    config = os.path.join(root, EXTRA_PATHS_FILE)
    if os.path.isfile(config):
        try:
            from utils.extra_config import load_extra_path_config

            load_extra_path_config(config)
        except Exception as exc:
            # A yaml error's text has the line and column, on several lines; its repr has neither.
            reason = " ".join(failure_text(exc).split())
            raise RuntimeError(
                f"this Worker could not read {config!r} on this host ({type(exc).__name__}: {reason}). ComfyUI "
                "takes extra model and custom node folders from that file, and does not start with one "
                "it cannot read. Correct the file or remove it, then click Reset attached mesh and "
                "queue again.") from exc
    output = folder_paths.get_output_directory()
    for kind in OUTPUT_MODEL_FOLDERS:
        folder_paths.add_model_folder_path(kind, os.path.join(output, kind))


def add_comfy_modules_path() -> None:
    """Let a pack import ComfyUI's inner modules by their bare names. Never raises.

    ComfyUI puts its ``comfy`` folder first on ``sys.path`` before its packs
    load, for packs that say ``import model_management``. ``comfy/utils.py``
    would then answer for ComfyUI's ``utils`` package, which ComfyUI has
    imported by that time, so it is imported here first.
    """
    try:
        import folder_paths
        import utils  # noqa: F401

        inner = os.path.join(os.path.dirname(os.path.realpath(folder_paths.__file__)), "comfy")
    except Exception as exc:
        safe_call(log.warning, "ComfyUI's comfy folder was not put on the import path (%s); a pack that "
                  "imports one of its modules by a bare name may fail here", failure_summary(exc))
        return
    if inner not in sys.path:
        sys.path.insert(0, inner)
