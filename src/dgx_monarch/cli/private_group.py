"""One rule for "no other account can write this folder", shared by host payloads.

Ubuntu gives each account its own private group and a 0002 umask, so folders
other tools create read 0775. Group write by a group whose only member is
this account lets nobody else write, so it passes; group write by any other
group, or write by others, does not. ``SOURCE`` is the function's own text,
for payloads that run on a host's system Python with no package to import.

The Worker's lock folders (``~/.local``, ``~/.local/state`` and
``~/.local/state/dgx-monarch``) stay strictly private: the generation helper
inside every installed Worker unit checks them that way, and its bytes cannot
change.
"""
from __future__ import annotations

import inspect
import os


def others_can_write(info: os.stat_result) -> bool:
    """True when an account other than this one could write where ``info`` was read."""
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
    return bool((members | set(group.gr_mem)) - {user})


SOURCE = inspect.getsource(others_can_write)
