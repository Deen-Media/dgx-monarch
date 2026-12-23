"""A cgroup memory limit the Worker cannot know leaves no room, so the make-room step writes nothing.

Before, a file that existed but could not be read or held no byte count read
as "no limit" alike with "max", as did a set limit beside an unreadable
usage and an unreadable ``/proc/self/cgroup``, and the step trusted the
host's MemAvailable, up to 16 GiB of writes past a limit it could not see.
"max" and a file that does not exist still set no limit.
"""
from __future__ import annotations

import builtins
import functools

import pytest

from dgx_monarch.actor import cgroup_room, context_room

GIB = 1 << 30
DENIED = "Permission denied"


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    monkeypatch.setattr(cgroup_room, "_WARNED", set(), raising=False)


def _tree(tmp_path, files: dict[str, str], proc_text: str):
    root = tmp_path / "sys"
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text + "\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text(proc_text)
    return str(proc), str(root)


def _deny(monkeypatch, *paths: str) -> None:
    """``open`` on these paths fails as a file this user may not read does, root or not."""
    real_open = builtins.open
    denied = {str(path) for path in paths}

    def guarded(path, *args, **kwargs):
        if str(path) in denied:
            raise PermissionError(13, DENIED, str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(cgroup_room, "open", guarded, raising=False)


V2 = "0::/worker.slice\n"
V1 = "4:memory:/w\n"
UNKNOWN = [
    # (proc text, files, the file that cannot be read or None, the file the warning names)
    (V2, {"worker.slice/memory.max": str(10 * GIB), "worker.slice/memory.current": str(4 * GIB)},
     "worker.slice/memory.max", "worker.slice/memory.max"),
    (V2, {"worker.slice/memory.max": "10G", "worker.slice/memory.current": str(4 * GIB)},
     None, "worker.slice/memory.max"),
    (V2, {"worker.slice/memory.max": "max", "worker.slice/memory.high": str(10 * GIB),
          "worker.slice/memory.current": str(4 * GIB)},
     "worker.slice/memory.high", "worker.slice/memory.high"),
    (V2, {"worker.slice/memory.max": str(10 * GIB), "worker.slice/memory.current": str(4 * GIB)},
     "worker.slice/memory.current", "worker.slice/memory.current"),
    (V2, {"worker.slice/memory.max": str(10 * GIB), "worker.slice/memory.current": "lots"},
     None, "worker.slice/memory.current"),
    (V1, {"memory/w/memory.limit_in_bytes": str(8 * GIB), "memory/w/memory.usage_in_bytes": str(GIB)},
     "memory/w/memory.limit_in_bytes", "memory/w/memory.limit_in_bytes"),
    (V1, {"memory/w/memory.limit_in_bytes": "8 GiB", "memory/w/memory.usage_in_bytes": str(GIB)},
     None, "memory/w/memory.limit_in_bytes"),
    (V1, {"memory/w/memory.limit_in_bytes": str(8 * GIB), "memory/w/memory.usage_in_bytes": str(GIB)},
     "memory/w/memory.usage_in_bytes", "memory/w/memory.usage_in_bytes"),
    # Missing usage file beside a set finite limit (v2 max, v2 high, v1, ancestors, hybrid).
    (V2, {"worker.slice/memory.max": str(10 * GIB)},
     None, "worker.slice/memory.current"),
    (V2, {"worker.slice/memory.max": "max", "worker.slice/memory.high": str(10 * GIB)},
     None, "worker.slice/memory.current"),
    (V2, {"worker.slice/memory.max": str(10 * GIB), "worker.slice/memory.current": "max"},
     None, "worker.slice/memory.current"),
    (V1, {"memory/w/memory.limit_in_bytes": str(8 * GIB)},
     None, "memory/w/memory.usage_in_bytes"),
    (V1, {"memory/w/memory.limit_in_bytes": str(8 * GIB), "memory/w/memory.usage_in_bytes": "max"},
     None, "memory/w/memory.usage_in_bytes"),
    (V1, {"memory/w/memory.limit_in_bytes": "max", "memory/w/memory.usage_in_bytes": str(GIB)},
     None, "memory/w/memory.limit_in_bytes"),
    ("0::/parent.slice/worker.slice\n",
     {"parent.slice/memory.max": str(12 * GIB),
      "parent.slice/worker.slice/memory.max": str(10 * GIB),
      "parent.slice/worker.slice/memory.current": str(2 * GIB)},
     None, "parent.slice/memory.current"),
    ("4:memory:/parent/w\n",
     {"memory/parent/memory.limit_in_bytes": str(12 * GIB),
      "memory/parent/w/memory.limit_in_bytes": str(10 * GIB),
      "memory/parent/w/memory.usage_in_bytes": str(2 * GIB)},
     None, "memory/parent/memory.usage_in_bytes"),
    (V2 + V1,
     {"worker.slice/memory.max": str(10 * GIB), "worker.slice/memory.current": str(2 * GIB),
      "memory/w/memory.limit_in_bytes": str(8 * GIB)},
     None, "memory/w/memory.usage_in_bytes"),
    (V2 + V1,
     {"worker.slice/memory.max": str(10 * GIB),
      "memory/w/memory.limit_in_bytes": str(8 * GIB), "memory/w/memory.usage_in_bytes": str(GIB)},
     None, "worker.slice/memory.current"),
]


@pytest.mark.parametrize(("proc_text", "files", "unreadable", "named"), UNKNOWN)
def test_a_limit_that_cannot_be_known_leaves_no_room_and_names_the_file(
        tmp_path, monkeypatch, caplog, proc_text, files, unreadable, named):
    proc, root = _tree(tmp_path, files, proc_text)
    if unreadable:
        _deny(monkeypatch, f"{root}/{unreadable}")
    with caplog.at_level("WARNING", logger="dgx_monarch.actor.cgroup_room"):
        assert cgroup_room.cgroup_headroom(proc, root) == 0
        assert cgroup_room.cgroup_headroom(proc, root) == 0
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) == 1 and f"{root}/{named}" in warnings[0], warnings


def test_an_unreadable_proc_self_cgroup_leaves_no_room(tmp_path, monkeypatch):
    proc, root = _tree(tmp_path, {}, V2)
    _deny(monkeypatch, proc)
    assert cgroup_room.cgroup_headroom(proc, root) == 0


def test_traversal_path_in_proc_cgroup_leaves_no_room_and_absent_controller_sets_no_limit(tmp_path):
    for sub in ("t2", "t1", "absent_ctrl"):
        (tmp_path / sub).mkdir()
    proc_v2, root_v2 = _tree(tmp_path / "t2", {}, "0::/../../escape\n")
    assert cgroup_room.cgroup_headroom(proc_v2, root_v2) == 0
    proc_v1, root_v1 = _tree(tmp_path / "t1", {}, "4:memory:/../escape\n")
    assert cgroup_room.cgroup_headroom(proc_v1, root_v1) == 0
    proc_none, root_none = _tree(tmp_path / "absent_ctrl", {}, "2:cpu,cpuacct:/worker.slice\n")
    assert cgroup_room.cgroup_headroom(proc_none, root_none) is None


@pytest.mark.parametrize(("proc_text", "files", "unreadable"), [
    (V2, {"worker.slice/memory.max": "max", "worker.slice/memory.high": "max",
          "worker.slice/memory.current": str(4 * GIB)}, None),
    (V2, {"worker.slice/memory.current": str(4 * GIB)}, None),           # no limit file at all
    (V2, {"worker.slice/memory.max": "max", "worker.slice/memory.current": str(4 * GIB)},
     "worker.slice/memory.current"),                                       # no limit to weigh it by
    (V1, {"memory/w/memory.limit_in_bytes": "9223372036854771712",
          "memory/w/memory.usage_in_bytes": str(GIB)}, None),
])
def test_max_and_absent_files_still_set_no_limit(tmp_path, monkeypatch, proc_text, files, unreadable):
    proc, root = _tree(tmp_path, files, proc_text)
    if unreadable:
        _deny(monkeypatch, f"{root}/{unreadable}")
    assert cgroup_room.cgroup_headroom(proc, root) is None
    assert cgroup_room.cgroup_headroom(str(tmp_path / "absent"), root) is None


def test_the_step_takes_nothing_under_a_limit_it_cannot_know(tmp_path, monkeypatch):
    """Free memory is short and the host has plenty available; the unread limit wins."""
    proc, root = _tree(tmp_path, {"worker.slice/memory.max": "10G",
                                  "worker.slice/memory.current": str(4 * GIB)}, V2)
    monkeypatch.setattr(context_room, "meminfo", lambda: (int(4 * GIB), int(60 * GIB)))
    monkeypatch.setattr(context_room, "cgroup_headroom", functools.partial(cgroup_room.cgroup_headroom, proc, root))
    assert context_room.room_reading() == (int(4 * GIB), 0)
    taken: list[int] = []
    outcome = context_room.make_room(shares=lambda: True, take=taken.append, preload=lambda: None)
    assert outcome.state == "skipped" and taken == []
    assert outcome.why.startswith("0.0 GiB available is under the")


def test_room_reading_is_a_point_in_time_sample_not_a_reservation(tmp_path, monkeypatch):
    proc, root = _tree(
        tmp_path,
        {"worker.slice/memory.max": str(30 * GIB), "worker.slice/memory.current": str(5 * GIB)},
        V2,
    )
    monkeypatch.setattr(context_room, "meminfo", lambda: (int(4 * GIB), int(60 * GIB)))
    monkeypatch.setattr(context_room, "cgroup_headroom", functools.partial(cgroup_room.cgroup_headroom, proc, root))
    assert context_room.room_reading() == (int(4 * GIB), int(25 * GIB))
    # Another process consumes 15 GiB between samples; the next read reflects the tighter bound.
    (tmp_path / "sys/worker.slice/memory.current").write_text(f"{20 * GIB}\n")
    assert context_room.room_reading() == (int(4 * GIB), int(10 * GIB))
