"""Single ComfyUI checkout resolution rule shared across tests and canary scripts.

Both ``COMFYUI_DIR`` and ``COMFY_DIR`` are accepted. When neither environment
variable is set, resolution falls back to one documented default
(``~/ComfyUI``). When both variables are set, they must resolve to the same
canonical path; conflicting roots fail explicitly with :class:`ComfyDirError`.
An explicitly configured path that is empty, malformed, not an existing
directory, or not a ComfyUI checkout (missing ``comfy/options.py``) also fails
explicitly rather than silently falling back or skipping.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

COMFY_ENV_VARS = ("COMFY_DIR", "COMFYUI_DIR")
DEFAULT_COMFY_DIR = "~/ComfyUI"


class ComfyDirError(ValueError):
    """Raised when COMFY_DIR / COMFYUI_DIR configuration is conflicting or invalid."""


def _is_comfy_checkout(path: Path) -> bool:
    return path.is_dir() and (path / "comfy" / "options.py").is_file()


def _parse_configured(name: str, raw: str) -> Path:
    if not raw or raw != raw.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ComfyDirError(f"{name} is set to an empty or malformed path: {raw!r}")
    # Resolve symlinks before collapsing ".." so paths like link/../ComfyUI follow
    # OS traversal rather than lexical parent elimination.
    return Path(os.path.realpath(os.path.expanduser(raw)))


def comfy_dir_configured(*, env: Mapping[str, str] | None = None) -> bool:
    """True when either ``COMFY_DIR`` or ``COMFYUI_DIR`` is present in the environment."""
    source = os.environ if env is None else env
    return any(name in source for name in COMFY_ENV_VARS)


def has_comfy_options(comfy_dir: Path | str | None) -> bool:
    """True when ``comfy/options.py`` exists under ``comfy_dir`` or an entry on ``sys.path``."""
    if comfy_dir is not None and (Path(comfy_dir) / "comfy" / "options.py").is_file():
        return True
    return any((Path(entry or ".") / "comfy" / "options.py").is_file() for entry in sys.path)


def resolve_comfy_dir(
    *,
    env: Mapping[str, str] | None = None,
    default: str | os.PathLike[str] | None = DEFAULT_COMFY_DIR,
    must_exist: bool = False,
) -> Path | None:
    """Resolve the ComfyUI checkout root from ``COMFY_DIR`` / ``COMFYUI_DIR``.

    - Either variable alone: must name an existing ComfyUI checkout directory, else
      raises :class:`ComfyDirError`.
    - Both variables set: must resolve to the same canonical directory, else raises
      :class:`ComfyDirError`.
    - Neither variable set: uses ``default`` (``~/ComfyUI``). When ``must_exist`` is
      True, raises :class:`ComfyDirError` if that default checkout is absent; when
      False, returns ``None`` so real-ComfyUI pytest fixtures can skip cleanly in
      Comfy-free environments.
    """
    source = os.environ if env is None else env
    raw_comfy = source.get("COMFY_DIR")
    raw_comfyui = source.get("COMFYUI_DIR")

    explicit = False
    if raw_comfy is not None and raw_comfyui is not None:
        can_comfy = _parse_configured("COMFY_DIR", raw_comfy)
        can_comfyui = _parse_configured("COMFYUI_DIR", raw_comfyui)
        if can_comfy != can_comfyui:
            raise ComfyDirError(
                f"Conflicting COMFY_DIR ({raw_comfy!r} -> {can_comfy}) and "
                f"COMFYUI_DIR ({raw_comfyui!r} -> {can_comfyui})"
            )
        chosen, explicit = can_comfyui, True
    elif raw_comfy is not None:
        chosen, explicit = _parse_configured("COMFY_DIR", raw_comfy), True
    elif raw_comfyui is not None:
        chosen, explicit = _parse_configured("COMFYUI_DIR", raw_comfyui), True
    else:
        if default is None:
            return None
        chosen = Path(os.path.realpath(os.path.expanduser(str(default))))

    if explicit:
        if not chosen.is_dir():
            raise ComfyDirError(f"Configured ComfyUI directory does not exist or is not a directory: {chosen}")
        if not _is_comfy_checkout(chosen):
            raise ComfyDirError(
                f"Configured ComfyUI directory is not a ComfyUI checkout (missing comfy/options.py): {chosen}"
            )
        return chosen
    if not _is_comfy_checkout(chosen):
        if must_exist:
            raise ComfyDirError(
                f"ComfyUI checkout does not exist at default path: {chosen} "
                "(set COMFYUI_DIR or COMFY_DIR)"
            )
        return None
    return chosen


def require_comfy_dir(
    *,
    env: Mapping[str, str] | None = None,
    default: str | os.PathLike[str] | None = DEFAULT_COMFY_DIR,
) -> Path:
    """Resolve an existing ComfyUI checkout directory or fail explicitly with :class:`ComfyDirError`."""
    resolved = resolve_comfy_dir(env=env, default=default, must_exist=True)
    if resolved is None:
        raise ComfyDirError("No ComfyUI directory configured (set COMFYUI_DIR or COMFY_DIR)")
    return resolved


def optional_comfy_dir(
    *,
    env: Mapping[str, str] | None = None,
    default: str | os.PathLike[str] | None = DEFAULT_COMFY_DIR,
) -> Path | None:
    """Resolve an optional ComfyUI checkout directory; still fails loudly on conflict or invalid env value."""
    return resolve_comfy_dir(env=env, default=default, must_exist=False)
