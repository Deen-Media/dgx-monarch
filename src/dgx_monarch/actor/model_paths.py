"""Resolve a model name, as loader widgets show it, to this host's file.

Model files are referenced by name so each host resolves against its own
models directory; the requirement is the same relative layout on all hosts.
``comfy_bridge`` re-exports ``resolve_model_path``, where its callers read it.
"""
from __future__ import annotations

from typing import Any


def _searched(folder_paths: Any, kind: str) -> str:
    """The folders this Worker looked in, and how to add one, for the refusal."""
    try:
        folders = [str(folder) for folder in folder_paths.get_folder_paths(kind)]
    except Exception:  # an unknown kind has no folders to name
        return ""
    if not folders:
        return ""
    return (
        f" This Worker looked in {', '.join(folders)}. If the file is in another folder, name that "
        "folder in extra_model_paths.yaml in the ComfyUI folder of every worker host, then click "
        "Reset attached mesh. A Worker reads that file when it starts and does not see ComfyUI's "
        "start flags, such as --extra-model-paths-config, --base-directory, --models-directory "
        "and --output-directory."
    )


def resolve_model_path(kind: str, name: str) -> str:
    """Resolve a model NAME (as shown in loader widgets) to this host's path.

    A missing file says "here"; the driver names the box (worker_box.py).
    """
    import folder_paths

    path = folder_paths.get_full_path(kind, name)
    if path is None:
        raise FileNotFoundError(
            f"model {name!r} (kind {kind!r}) was not found here. "
            "Cluster renders need the model present on every worker host under the same name."
            + _searched(folder_paths, kind)
        )
    return path
