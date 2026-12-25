"""Ownership of the private, suffix-preserving stock loader path."""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any

from .. import refusal
from ..mesh_safety import ArtifactBindingError
from ..safetensors_header import open_regular_file


def compatible_projection(previous: str, requested: str) -> bool:
    """A normalized base key or rounded stack key cannot attest to a different load."""
    from ..residency_mode import normalize_options
    from .model_store import lora_signature

    if previous == requested:
        return True
    _, old_options, old_stack = json.loads(previous)
    _, options, stack = json.loads(requested)
    if normalize_options(old_options) != normalize_options(options):
        return True
    return (json.dumps(old_options) == json.dumps(options)
            and lora_signature(old_stack) != lora_signature(stack))


def bind_factories(pin: Any, held: Any) -> None:
    """Refresh only these two patchers. Earlier clones keep their invalid generation."""
    factory, args = held.base_patcher.cached_patcher_init
    if (factory != pin.reopen or len(args) != 3
            or held.active_patcher.cached_patcher_init is not held.base_patcher.cached_patcher_init):
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "stock checkpoint clone lost its deferred loader." + refusal.BINDING_ALTERNATIVE))
    replacement = (pin.reopen, (args[0], args[1], pin._held))
    held.base_patcher.cached_patcher_init = held.active_patcher.cached_patcher_init = replacement


class _NativeFiles:
    """Place an alias with the file's own name inside the descriptor owner's private directory."""

    stat = staticmethod(os.stat)
    fstat = staticmethod(os.fstat)
    close = staticmethod(os.close)
    unlink = staticmethod(os.unlink)

    @property
    def available(self) -> bool:
        return os.path.isdir(f"/proc/{os.getpid()}/fd")

    @staticmethod
    def for_pin() -> _NativeFiles:
        return _NativeFiles()

    def __init__(self) -> None:
        self.directory: tempfile.TemporaryDirectory[str] | None = None
        self.owner: Any = None
        self.stem = "weights"

    def open(self, path: str, flags: int) -> int:
        # ComfyUI puts the path it was given in its load errors, and looks for "lora"
        # in the file name, so the alias keeps the name the user chose.
        self.stem = os.path.splitext(os.path.basename(path))[0] or self.stem
        self.owner = open(path, "rb", buffering=0, opener=lambda name, mode: open_regular_file(name))
        return self.owner.fileno()

    def alias(self, fd: int, suffix: str) -> str:
        self.directory = tempfile.TemporaryDirectory(prefix="dgxm-stock-")
        path = os.path.join(self.directory.name, self.stem + suffix)
        os.symlink(f"/proc/{os.getpid()}/fd/{fd}", path)
        return path

    def release_directory(self) -> None:
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None

    def release(self) -> None:
        if self.owner is not None:
            self.owner.close()
            self.owner = None


def close_pin(pin: Any) -> None:
    """Directory removal can be retried. An interrupted file close cannot."""
    pin.revoked = True
    if pin.uncertain:
        raise RuntimeError("stock file descriptor close outcome is uncertain")
    files = pin.files
    if pin.alias is not None:
        try:
            files.unlink(pin.alias)
        except FileNotFoundError:
            pass
        pin.alias = None
    if hasattr(files, "release_directory"):
        files.release_directory()
    if hasattr(files, "release") or pin.fd >= 0:
        pin.uncertain = True
        if hasattr(files, "release"):
            files.release()
        else:
            files.close(pin.fd)
        pin.fd = -1
        pin.uncertain = False
