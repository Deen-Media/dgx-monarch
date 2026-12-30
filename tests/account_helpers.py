"""Made-up accounts for tests of the private group rule, whatever accounts the test machine has."""
from __future__ import annotations

import os
from types import SimpleNamespace


def only_group(monkeypatch, gid: int, *members: str, name: str = "operator", group: str | None = None,
               primary: int | None = None, listed: bool = True, others: tuple[str, ...] = ()) -> None:
    """Make ``name`` this account and ``gid`` the group ``group``, by default its private one.

    ``members`` are the accounts the group itself lists beside this one, ``others`` accounts whose primary
    group it is. ``primary`` is this account's own primary group. ``listed`` is False for an account database
    that knows an account when asked for it and lists none, as a directory service does.
    """
    owner = SimpleNamespace(pw_name=name, pw_uid=os.geteuid(), pw_gid=gid if primary is None else primary,
                            pw_dir=os.path.expanduser("~"))
    rows = [SimpleNamespace(pw_name=other, pw_uid=os.geteuid() + 1 + index, pw_gid=gid)
            for index, other in enumerate(others)]
    monkeypatch.setattr("pwd.getpwuid", lambda _uid: owner)
    monkeypatch.setattr("pwd.getpwall", lambda: [owner, *rows] if listed else [])
    monkeypatch.setattr("grp.getgrgid", lambda _gid: SimpleNamespace(
        gr_name=group or name, gr_gid=gid, gr_mem=[*((name,) if listed and members else ()), *members]))
