"""One rule for "no other account can write this folder", shared by host payloads.

Ubuntu gives each account its own private group and a 0002 umask, so folders
other tools create read 0775. Group write by the account's private group lets
nobody else write, so it passes; group write by any other group, or write by
others, does not. The private group is the account's primary group, has the
account's name and no other known member. The lists of members alone prove
nothing: a directory service such as sssd does not list its accounts, so a
group that all of them share can read as empty. A POSIX access list changes that: the
group bits then show the list's mask, and a named entry may give another
account write while the folder still reads 0775 by the private group. So
group write by a private group passes only when the path carries no access
list (``system.posix_acl_access``), and an access list that cannot be read
counts as one. A filesystem with no extended attributes (ENOTSUP) carries
none. An NFSv4 access list is not read: on such a mount this rule sees only
the mode.

``SOURCE`` is the functions' own text, for payloads that run on a host's
system Python with no package to import.

The Worker's lock folders (``~/.local``, ``~/.local/state`` and
``~/.local/state/dgx-monarch``) stay strictly private: the generation helper
inside every installed Worker unit checks them that way, and its bytes cannot
change. So every command that may be the first to create one of them creates
each missing level without group write, whatever the umask;
``make_private_directories`` does that for a command with no walk of its own.
"""
from __future__ import annotations

import inspect
import os
from pathlib import Path


def has_access_list(where):
    """True when ``where`` (a path, not followed, or a descriptor) carries a POSIX access list, or that cannot be read."""
    import errno
    import os
    try:
        if isinstance(where, int):
            os.getxattr(where, 'system.posix_acl_access')
        else:
            os.getxattr(where, 'system.posix_acl_access', follow_symlinks=False)
    except AttributeError:
        return True
    except OSError as exc:
        return exc.errno not in (errno.ENODATA, errno.ENOTSUP, errno.EOPNOTSUPP)
    return True


def shared_group(gid, uid):
    """True unless ``gid`` is the private group of account ``uid``: its primary group, of its name, with nobody else in it."""
    import grp
    import pwd
    try:
        user = pwd.getpwuid(uid)
        group = grp.getgrgid(gid)
    except KeyError:
        return True
    members = {entry.pw_name for entry in pwd.getpwall() if entry.pw_gid == gid} | set(group.gr_mem)
    return user.pw_gid != gid or group.gr_name != user.pw_name or bool(members - {user.pw_name})


def others_can_write(info, where):
    """True when an account other than this one could write ``where``, whose stat is ``info``."""
    import os
    if info.st_mode & 0o002:
        return True
    if not info.st_mode & 0o020:
        return False
    return shared_group(info.st_gid, os.geteuid()) or has_access_list(where)


def open_folder(path: Path | str, *, dir_fd: int | None = None, last: bool = False) -> int:
    """Open one folder of a walk, never a link. One on the way needs only the right to enter it, not to list it.

    A folder that this account may not list, such as ``/home`` with mode 0711, gives a descriptor that serves
    ``fstat`` and as ``dir_fd``; its access list then reads as one that cannot be read (``has_access_list``).
    The ``last`` folder of a walk that ends in a write is flushed, and that needs the right to read it.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        return os.open(path, flags, dir_fd=dir_fd)
    except PermissionError:
        if last:
            raise
        return os.open(path, flags | os.O_PATH, dir_fd=dir_fd)


def make_private_directories(path: Path | str) -> None:
    """Create each missing directory down to ``path`` with mode 0700.

    ``mkdir(parents=True, mode=0o700)`` and ``os.makedirs`` give that mode to
    the last directory alone: the others take the umask, 0775 on Ubuntu.
    """
    missing: list[Path] = []
    probe = Path(path)
    while not os.path.lexists(probe) and probe != probe.parent:
        missing.append(probe)
        probe = probe.parent
    for entry in reversed(missing):
        try:
            os.mkdir(entry, 0o700)
        except FileExistsError:
            pass


SOURCE = "\n\n".join(inspect.getsource(part) for part in (has_access_list, shared_group, others_can_write))
