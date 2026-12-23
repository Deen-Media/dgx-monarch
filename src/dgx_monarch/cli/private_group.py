"""One rule for "no other account can write this folder", shared by host payloads.

Ubuntu gives each account its own private group and a 0002 umask, so folders
other tools create read 0775. Group write by a group whose only member is
this account lets nobody else write, so it passes; group write by any other
group, or write by others, does not. A POSIX access list changes that: the
group bits then show the list's mask, and a named entry may give another
account write while the folder still reads 0775 by the private group. So
group write by a private group passes only when the path carries no access
list (``system.posix_acl_access``), and an access list that cannot be read
counts as one. A filesystem with no extended attributes (ENOTSUP) carries
none. An NFSv4 access list is not read: on such a mount this rule sees only
the mode.

``SOURCE`` is the functions' own text, for payloads that run on a host's
system Python with no package to import; ``ACCESS_LIST_SOURCE`` is the access
list check alone, for payloads that keep their own group test.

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


def others_can_write(info: os.stat_result, where) -> bool:
    """True when an account other than this one could write ``where``, whose stat is ``info``."""
    import grp
    import pwd
    if info.st_mode & 0o002:
        return True
    if not info.st_mode & 0o020:
        return False
    try:
        user = pwd.getpwuid(os.geteuid()).pw_name
        group = grp.getgrgid(info.st_gid)
        members = {entry.pw_name for entry in pwd.getpwall() if entry.pw_gid == info.st_gid}
    except KeyError:
        return True
    return bool((members | set(group.gr_mem)) - {user}) or has_access_list(where)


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


ACCESS_LIST_SOURCE = inspect.getsource(has_access_list)
SOURCE = ACCESS_LIST_SOURCE + "\n\n" + inspect.getsource(others_can_write)
