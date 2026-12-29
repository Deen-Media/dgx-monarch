"""Owner-controlled Python interpreter path and ancestor verification for Studio services."""
from __future__ import annotations

import hashlib
import io
import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..cli.private_group import open_folder
from .contracts import StudioError

_MAX_SYMLINK_HOPS = 40
_MAX_PYVENV_BYTES = 65536
_PYVENV_DIR_KEYS = frozenset({"home", "base-prefix", "base-exec-prefix"})
_PYVENV_FILE_KEYS = frozenset({"executable", "base-executable"})


def _check_trusted_directory(
    path: Path,
    allowed_uids: frozenset[int],
    *,
    strict: bool,
    others_can_write: Callable[[os.stat_result, Path | str | int], bool],
    untrusted_error: Callable[[str], StudioError],
    unavailable_error: Callable[[str], StudioError],
) -> None:
    """Verify one real directory without following symlinks."""
    try:
        descriptor = open_folder(path)
    except OSError as exc:
        raise unavailable_error("Driver Python interpreter is unavailable.") from exc
    try:
        info = os.fstat(descriptor)
        writable = others_can_write(info, descriptor)
    finally:
        os.close(descriptor)
    if not stat.S_ISDIR(info.st_mode):
        raise unavailable_error("Driver Python interpreter is unavailable.")
    if info.st_uid in allowed_uids and not writable:
        return
    if not strict and info.st_uid == 0 and stat.S_IMODE(info.st_mode) == 0o1777:
        return
    raise untrusted_error("Driver Python interpreter is not owner-controlled.")


def _walk_trusted_path(
    target: Path,
    allowed_uids: frozenset[int],
    *,
    expect_dir: bool,
    others_can_write: Callable[[os.stat_result, Path | str | int], bool],
    untrusted_error: Callable[[str], StudioError],
    unavailable_error: Callable[[str], StudioError],
) -> tuple[Path, os.stat_result | None]:
    """Walk an absolute path, validating every ancestor, symlink hop, and leaf."""
    current = Path("/")
    _check_trusted_directory(
        current, allowed_uids, strict=expect_dir and target == current, others_can_write=others_can_write,
        untrusted_error=untrusted_error, unavailable_error=unavailable_error)
    pending = list(target.parts[1:])
    hops = 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            current = current.parent
            _check_trusted_directory(
                current, allowed_uids, strict=expect_dir and not pending, others_can_write=others_can_write,
                untrusted_error=untrusted_error, unavailable_error=unavailable_error)
            continue
        candidate = current / part
        try:
            st = candidate.lstat()
        except OSError as exc:
            raise unavailable_error("Driver Python interpreter is unavailable.") from exc
        if stat.S_ISLNK(st.st_mode):
            # The hop limit alone ends a loop. A link met twice need not be one: a linked folder
            # can hold an interpreter link whose own text goes through the same folder link.
            hops += 1
            if hops > _MAX_SYMLINK_HOPS or st.st_uid not in allowed_uids:
                raise untrusted_error("Driver Python interpreter is not owner-controlled.")
            _check_trusted_directory(
                current, allowed_uids, strict=True, others_can_write=others_can_write,
                untrusted_error=untrusted_error, unavailable_error=unavailable_error)
            try:
                raw = Path(os.readlink(candidate))
            except OSError as exc:
                raise unavailable_error("Driver Python interpreter is unavailable.") from exc
            if raw.is_absolute():
                current = Path("/")
                _check_trusted_directory(
                    current, allowed_uids, strict=False, others_can_write=others_can_write,
                    untrusted_error=untrusted_error, unavailable_error=unavailable_error)
                pending = list(raw.parts[1:]) + pending
            else:
                pending = list(raw.parts) + pending
            continue
        if pending or expect_dir:
            if not stat.S_ISDIR(st.st_mode):
                raise unavailable_error("Driver Python interpreter is unavailable.")
            _check_trusted_directory(
                candidate, allowed_uids, strict=expect_dir and not pending, others_can_write=others_can_write,
                untrusted_error=untrusted_error, unavailable_error=unavailable_error)
            current = candidate
            continue
        _check_trusted_directory(
            current, allowed_uids, strict=True, others_can_write=others_can_write,
            untrusted_error=untrusted_error, unavailable_error=unavailable_error)
        try:
            descriptor = os.open(candidate, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError as exc:
            raise unavailable_error("Driver Python interpreter is unavailable.") from exc
        try:
            info = os.fstat(descriptor)
            writable = others_can_write(info, descriptor)
        finally:
            os.close(descriptor)
        try:
            after = candidate.lstat()
        except OSError as exc:
            raise unavailable_error("Driver Python interpreter is unavailable.") from exc
        if (not stat.S_ISREG(info.st_mode) or info.st_uid not in allowed_uids or writable
                or (info.st_dev, info.st_ino, info.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_mtime_ns)):
            raise untrusted_error("Driver Python interpreter is not owner-controlled.")
        return candidate, info
    if expect_dir:
        return current, None
    raise untrusted_error("Driver Python interpreter is not owner-controlled.")


def verify_interpreter_path(
    executable: Path,
    allowed_uids: frozenset[int],
    *,
    others_can_write: Callable[[os.stat_result, Path | str | int], bool],
    untrusted_error: Callable[[str], StudioError],
    unavailable_error: Callable[[str], StudioError],
) -> tuple[Path, os.stat_result]:
    """Walk an interpreter path, verifying pyvenv.cfg parents, symlink hops, ancestors, and target."""
    if not executable.is_absolute() or ".." in executable.parts or "." in executable.parts or not executable.name:
        raise untrusted_error("Driver Python interpreter is not owner-controlled.")
    for pyvenv_dir in (executable.parent, executable.parent.parent):
        _walk_trusted_path(
            pyvenv_dir, allowed_uids, expect_dir=True, others_can_write=others_can_write,
            untrusted_error=untrusted_error, unavailable_error=unavailable_error)
    resolved, info = _walk_trusted_path(
        executable, allowed_uids, expect_dir=False, others_can_write=others_can_write,
        untrusted_error=untrusted_error, unavailable_error=unavailable_error)
    if info is None:
        raise untrusted_error("Driver Python interpreter is not owner-controlled.")
    return resolved, info


def _stable_identity(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _read_trusted_pyvenv(
    path: Path,
    allowed_uids: frozenset[int],
    *,
    others_can_write: Callable[[os.stat_result, Path | str | int], bool],
    config_error: Callable[[str], StudioError],
) -> bytes | None:
    """Open, verify, and stably read one pyvenv.cfg without following symlinks."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise config_error("The Python environment configuration is not owner-controlled.") from exc
    try:
        before = os.fstat(fd)
        if (not stat.S_ISREG(before.st_mode) or before.st_uid not in allowed_uids
                or others_can_write(before, fd) or before.st_size > _MAX_PYVENV_BYTES):
            raise config_error("The Python environment configuration is not owner-controlled.")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(fd, (_MAX_PYVENV_BYTES + 1) - total):
            chunks.append(chunk)
            total += len(chunk)
            if total > _MAX_PYVENV_BYTES:
                raise config_error("The Python environment configuration is not owner-controlled.")
        after = os.fstat(fd)
    finally:
        os.close(fd)
    try:
        current = path.lstat()
    except OSError as exc:
        raise config_error("The Python environment configuration changed while reading.") from exc
    data = b"".join(chunks)
    if (len(data) != before.st_size
            or _stable_identity(before) != _stable_identity(after)
            or _stable_identity(after) != _stable_identity(current)):
        raise config_error("The Python environment configuration changed while reading.")
    return data


def _verify_pyvenv_paths(
    data: bytes,
    allowed_uids: frozenset[int],
    *,
    others_can_write: Callable[[os.stat_result, Path | str | int], bool],
    config_error: Callable[[str], StudioError],
) -> list[dict[str, str]]:
    """Verify every path directive in pyvenv.cfg (home, base-prefix, executable) is owner-controlled."""
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise config_error("The Python environment configuration is unreadable.") from exc
    resolved_paths: list[dict[str, str]] = []
    for line in io.StringIO(text, newline=None):  # the lines that Python's own reader of the file sees
        key, sep, raw_value = line.partition("=")
        if not sep:
            continue
        norm = key.strip().lower()
        if norm not in _PYVENV_DIR_KEYS and norm not in _PYVENV_FILE_KEYS:
            continue
        value = raw_value.strip()
        if not value or not value.startswith("/"):
            raise config_error("The Python environment configuration references an invalid path.")
        raw_parts = value.split("/")
        if any(part in (".", "..") for part in raw_parts):
            raise config_error("The Python environment configuration references an invalid path.")
        target = Path(value)
        if norm in _PYVENV_DIR_KEYS:
            if norm == "home":
                _walk_trusted_path(
                    target.parent, allowed_uids, expect_dir=True, others_can_write=others_can_write,
                    untrusted_error=config_error, unavailable_error=config_error)
            resolved, _ = _walk_trusted_path(
                target, allowed_uids, expect_dir=True, others_can_write=others_can_write,
                untrusted_error=config_error, unavailable_error=config_error)
        else:
            resolved, _ = _walk_trusted_path(
                target, allowed_uids, expect_dir=False, others_can_write=others_can_write,
                untrusted_error=config_error, unavailable_error=config_error)
        resolved_paths.append({"key": norm, "resolved": str(resolved)})
    return resolved_paths


def verify_python_environment(
    executable: Path,
    allowed_uids: frozenset[int],
    *,
    others_can_write: Callable[[os.stat_result, Path | str | int], bool],
    untrusted_error: Callable[[str], StudioError],
    unavailable_error: Callable[[str], StudioError],
    config_error: Callable[[str], StudioError] | None = None,
) -> tuple[Path, os.stat_result, list[dict[str, Any]]]:
    """Verify interpreter path, symlinks, pyvenv.cfg files, and referenced base paths."""
    resolved, info = verify_interpreter_path(
        executable,
        allowed_uids,
        others_can_write=others_can_write,
        untrusted_error=untrusted_error,
        unavailable_error=unavailable_error,
    )
    cfg_err = config_error or untrusted_error
    environment: list[dict[str, Any]] = []
    for path in (executable.parent / "pyvenv.cfg", executable.parent.parent / "pyvenv.cfg"):
        data = _read_trusted_pyvenv(
            path, allowed_uids, others_can_write=others_can_write, config_error=cfg_err)
        entry: dict[str, Any] = {"path": str(path), "sha256": None}
        if data is not None:
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            paths = _verify_pyvenv_paths(
                data, allowed_uids, others_can_write=others_can_write, config_error=cfg_err)
            if paths:
                entry["paths"] = paths
        environment.append(entry)
    return resolved, info, environment
