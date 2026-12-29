"""Create and check, without following symlinks, the directories above a cluster config or its lock file."""

from __future__ import annotations

import os
import shlex
import stat
from collections.abc import Callable
from pathlib import Path

from .private_group import open_folder, others_can_write

# Plan blockers for a config folder that publication would refuse or could not write.
FOLDER_WRITABLE = "config_folder_writable_by_others"
FOLDER_LINKED = "config_folder_linked"
FOLDER_UNUSABLE = "config_folder_unusable"


def _replaceable(info: os.stat_result, descriptor: int, *, final: bool, private_group_ok: bool) -> bool:
    """True when another account could replace an entry here; above the final folder the sticky bit prevents that."""
    writable = others_can_write(info, descriptor) if private_group_ok else bool(info.st_mode & 0o022)
    return writable and (final or not info.st_mode & stat.S_ISVTX)


def config_parent_blocker(path: Path) -> str | None:
    """Name what would stop a config publication into ``path``, by the rule the publication uses; change nothing."""
    descriptor = open_folder(path.anchor)
    needed = os.W_OK | os.X_OK
    try:
        parts = path.parts[1:]
        for index, name in enumerate(parts):
            final = index == len(parts) - 1
            try:
                child = open_folder(name, dir_fd=descriptor, last=final)
            except FileNotFoundError:
                needed |= os.R_OK  # the publication makes this folder and those below it, and flushes its entry
                break
            except OSError:
                found = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                return FOLDER_LINKED if stat.S_ISLNK(found.st_mode) else FOLDER_UNUSABLE
            parent, descriptor = descriptor, child  # never close a released number again
            os.close(parent)
            info = os.fstat(descriptor)
            if _replaceable(info, descriptor, final=final, private_group_ok=True):
                return FOLDER_WRITABLE
            if final and info.st_uid != os.geteuid():
                return FOLDER_UNUSABLE
        usable = os.access(".", needed, dir_fd=descriptor, effective_ids=True)
        return None if usable else FOLDER_UNUSABLE
    except OSError:
        return FOLDER_UNUSABLE
    finally:
        os.close(descriptor)


def prepare_config_parent(
    path: Path, *, fsync: Callable[[int], None] = os.fsync, private_group_ok: bool = False
) -> None:
    """Create missing directories at 0700 and fsync each new entry; raise OSError on a symlink or unsafe component.

    ``private_group_ok`` admits group write by a group whose only member is this account (private_group.py).
    The lock folders keep the strict default.
    """
    if not isinstance(path, Path) or not path.is_absolute():
        raise ValueError("setup config parent must be absolute")
    descriptor = open_folder(path.anchor)
    pending = -1
    try:
        parts = path.parts[1:]
        for index, name in enumerate(parts):
            created = False
            final = index == len(parts) - 1
            try:
                child = open_folder(name, dir_fd=descriptor, last=final)
            except FileNotFoundError:
                if not os.access(".", os.R_OK, dir_fd=descriptor, effective_ids=True):
                    raise OSError("setup config parent may not be listed, so a new folder in it cannot be flushed") from None
                os.mkdir(name, 0o700, dir_fd=descriptor)
                created = True
                fsync(descriptor)
                child = open_folder(name, dir_fd=descriptor, last=final)
            pending = child
            info = os.fstat(child)
            safe_owner = info.st_uid == os.geteuid()
            if _replaceable(info, child, final=final, private_group_ok=private_group_ok):
                folder = str(Path(path.anchor, *parts[: index + 1]))
                raise OSError(f"{folder} (mode {stat.S_IMODE(info.st_mode):04o}) can be written by its group or "
                              f"others; run chmod go-w {shlex.quote(folder)}")
            if (
                not stat.S_ISDIR(info.st_mode)
                or (final and not safe_owner)
                or (created and (not safe_owner or info.st_mode & 0o077))
            ):
                raise OSError("setup config parent chain is unsafe")
            # Linux releases the number even when close(2) fails or an interrupt
            # follows it. Drop the number before the syscall and never retry it.
            # An interrupt that lands before the syscall leaks one directory fd.
            # This CLI process is short-lived, so that is the safer trade.
            owned, descriptor = descriptor, -1
            os.close(owned)
            descriptor, pending = pending, -1
    except BaseException:
        for owned in (descriptor, pending):
            if owned >= 0:
                try:
                    os.close(owned)
                except BaseException:
                    pass
        raise
    else:
        owned, descriptor = descriptor, -1
        os.close(owned)


def validate_real_parent(path: Path) -> None:
    metadata = path.lstat()
    if path.is_symlink() or not stat.S_ISDIR(metadata.st_mode):
        raise OSError("cluster config parent must be a real directory")
    if metadata.st_uid != os.geteuid():
        raise PermissionError("cluster config parent must be owned by the current user")
