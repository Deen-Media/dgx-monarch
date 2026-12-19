"""Resolve a model name, as loader widgets show it, to this host's file.

Model files are referenced by name so each host resolves against its own
models directory; the requirement is the same relative layout on all hosts.
``comfy_bridge`` re-exports ``resolve_model_path``, where its callers read it.
"""
from __future__ import annotations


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
        )
    return path
