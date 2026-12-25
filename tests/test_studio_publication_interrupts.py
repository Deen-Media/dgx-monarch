"""Publication and caller reporting against an in-memory directory."""
from __future__ import annotations

import errno
import re
import stat
from collections import Counter
from itertools import count
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest

from dgx_monarch.studio import private_file, sign_in
from dgx_monarch.studio.contracts import StudioError
from test_studio_publication_recovery import DATA, TARGET, Directory, Entry


class Interrupted(BaseException):
    """A synchronous interruption at a specific virtual call."""


class ObservedDirectory(Directory):
    def __init__(self):
        super().__init__()
        self.opened = []
        self.closed = []
        self.moves = []
        self.path = SimpleNamespace(realpath=str, samestat=self.same)

    @staticmethod
    def same(left, right):
        return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)

    def lstat(self, path):
        if path == TARGET.parent:
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=self.getuid())
        return super().lstat(path)

    def open(self, path, flags, mode=None):
        handle = super().open(path, flags, mode)
        self.opened.append(handle)
        return handle

    def close(self, handle):
        self.closed.append(handle)
        super().close(handle)

    def rename(self, source, destination):
        super().rename(source, destination)
        self.moves.append((source, destination))


@pytest.fixture
def box(monkeypatch):
    directory = ObservedDirectory()
    serial = count()
    monkeypatch.setattr(private_file, "os", directory)
    monkeypatch.setattr(sign_in, "os", directory)
    monkeypatch.setattr(private_file, "secrets", SimpleNamespace(token_hex=lambda n: f"{next(serial):0{2*n}x}"))
    yield directory
    assert directory.opened
    assert len(set(directory.opened)) == len(directory.opened)
    assert Counter(directory.closed) == Counter(directory.opened)
    assert not directory.handles and not directory.positions


def write(box, *, prior=False):
    if prior:
        box.names[TARGET] = box.previous
    return sign_in.write_private_file(
        TARGET, DATA.decode("ascii"), PurePosixPath("state"),
        earlier=re.compile("before"), taken="Destination occupied.",
    )


def report(error):
    return "\n".join([str(error), *getattr(error, "__notes__", ())])


def assert_recovery(error, *names):
    text = report(error)
    for name in names:
        assert str(name) in text
    if names:
        assert any(word in text.lower() for word in ("retained", "kept", "left", "remains"))
    assert "moved that file" not in text.lower()
    for value in ("abcdef", "foreign-data", "stage-data"):
        assert value not in text


@pytest.mark.parametrize("point", ["read", "before_link", "after_link"])
def test_interruption_after_move_accounts_for_every_surviving_name(box, point):
    stop = Interrupted("Interrupted after move")
    read = box.read
    rename = box.rename
    foreign = Entry(4, b"edited")
    observed = []

    def move(source, destination):
        if point != "read" and source == TARGET:
            box.names[source] = foreign
        rename(source, destination)

    def inspect(handle, size):
        if point == "read" and box.moves and box.handles[handle] is box.previous and not observed:
            observed.append(point)
            raise stop
        return read(handle, size)

    def restore(source, destination, **kwargs):
        assert source == box.moves[0][1] and destination == TARGET
        if point == "read" or observed:
            raise OSError(errno.EOPNOTSUPP, "No link")
        observed.append(point)
        if point == "after_link":
            assert TARGET not in box.names
            box.names[TARGET] = box.names[source]
        raise stop

    box.rename, box.read, box.link = move, inspect, restore
    with pytest.raises(Interrupted) as failure:
        write(box, prior=True)
    assert failure.value is stop and observed == [point]
    aside = box.moves[0][1]
    expected = box.previous if point == "read" else foreign
    assert expected.data == (b"before" if point == "read" else b"edited")
    if point == "after_link":
        assert box.names[TARGET] is foreign
    if TARGET in box.names:
        assert box.names[TARGET] is expected
    if aside in box.names:
        assert box.names[aside] is expected
        assert_recovery(stop, aside)
    else:
        assert box.names[TARGET] is expected
    assert set(box.names) <= {aside, TARGET}


@pytest.mark.parametrize("point", ["rename", "read", "link"])
@pytest.mark.parametrize("partial", [False, True])
def test_interrupted_rollback_preserves_the_publication_error_and_exact_bytes(box, point, partial):
    primary = OSError(errno.ENOSPC if partial else errno.EIO, "Publication failed")
    secondary = OSError(errno.EIO, "Move failed") if point == "rename" else Interrupted("Cleanup interrupted")
    write_chunk, sync, rename, read, link = box.write, box.fsync, box.rename, box.read, box.link
    prefix = DATA[:2] if partial else DATA
    foreign = Entry(4, prefix)
    reached = []

    def put(handle, view):
        if partial and box.handles[handle] is box.direct and box.direct.data:
            assert box.direct.data == prefix
            raise primary
        return write_chunk(handle, view)

    def finish(handle):
        if not partial and box.handles[handle] is box.direct:
            assert box.direct.data == prefix
            raise primary
        sync(handle)

    def move(source, destination):
        if source == TARGET and point == "link":
            box.names[source] = foreign
        rename(source, destination)
        if source == TARGET and point == "rename":
            reached.append(point)
            raise secondary

    def inspect(handle, size):
        if point == "read" and box.moves and box.handles[handle] is box.direct and not reached:
            reached.append(point)
            raise secondary
        return read(handle, size)

    def restore(source, destination, **kwargs):
        if point == "link" and source.suffix == ".old" and not reached:
            reached.append(point)
            raise secondary
        link(source, destination, **kwargs)

    box.write, box.fsync, box.rename, box.read, box.link = put, finish, move, inspect, restore
    with pytest.raises(OSError) as failure:
        write(box)
    assert failure.value is primary and reached == [point]
    assert "Publication failed" in report(primary)
    assert box.direct.data == prefix
    if point == "link":
        assert foreign in box.names.values() and foreign.data == prefix
    for name, entry in box.names.items():
        assert entry is (foreign if point == "link" else box.direct)
        assert entry.data == prefix
        assert_recovery(primary, name)


@pytest.mark.parametrize("committed", [False, True])
def test_interrupted_prior_restore_preserves_the_primary_failure(box, committed):
    primary = OSError(errno.EIO, "Publication failed")
    secondary = Interrupted("Restore interrupted")
    calls = []

    def link(source, destination, **kwargs):
        assert destination == TARGET and TARGET not in box.names
        if source.suffix == ".tmp":
            assert box.names[source].data == DATA
            raise primary
        assert box.names[source] is box.previous
        if not calls:
            calls.append(source)
            if committed:
                box.names[TARGET] = box.previous
            raise secondary
        raise OSError(errno.EOPNOTSUPP, "No link")

    box.link = link
    with pytest.raises(OSError) as failure:
        write(box, prior=True)
    assert failure.value is primary and "Publication failed" in report(primary)
    aside, = calls
    assert box.previous.data == b"before"
    assert set(box.names) <= {TARGET, aside}
    assert box.names and all(entry is box.previous for entry in box.names.values())
    if committed:
        assert box.names[TARGET] is box.previous
    if aside in box.names:
        assert_recovery(primary, aside)


@pytest.mark.parametrize("prior", ["absent", "retired", "kept"])
@pytest.mark.parametrize("stage", ["removed", "failed", "substituted"])
def test_collision_reports_all_retained_entries_without_misattributing_the_stage(box, prior, stage):
    foreign = Entry(4, b"foreign-data")
    replacement = Entry(5, b"stage-data")
    collision = FileExistsError(errno.EEXIST, "Occupied")
    unlink = box.unlink
    staged = {}

    def collide(source, destination, **kwargs):
        assert source.suffix == ".tmp" and destination == TARGET
        assert TARGET not in box.names and box.names[source].data == DATA
        staged[source] = box.names[source]
        box.names[TARGET] = foreign
        if stage == "substituted":
            box.names[source] = replacement
        raise collision

    def cleanup(path):
        if (path.suffix == ".tmp" and stage == "failed") or (path.suffix == ".old" and prior == "kept"):
            raise OSError(errno.EIO, "Cleanup failed")
        unlink(path)

    box.link, box.unlink = collide, cleanup
    with pytest.raises(StudioError) as failure:
        write(box, prior=prior != "absent")
    error = failure.value
    assert error.code == "token_file" and "Destination occupied." in str(error)
    cause = error.__cause__
    assert cause is collision or (isinstance(cause, private_file.EntryChanged) and cause.__context__ is collision)
    stage_name, = staged
    retained = {}
    if stage != "removed":
        retained[stage_name] = replacement if stage == "substituted" else staged[stage_name]
        assert retained[stage_name].data == (b"stage-data" if stage == "substituted" else DATA)
    if prior == "kept":
        retained[box.moves[0][1]] = box.previous
        assert box.previous.data == b"before"
    assert box.names == {TARGET: foreign} | retained
    assert foreign.data == b"foreign-data"
    assert_recovery(error, *retained)
    if not retained:
        assert str(error) == "Destination occupied."
    if stage == "removed":
        assert str(stage_name) not in str(error)
    if prior == "retired":
        assert str(box.moves[0][1]) not in str(error)


def test_changed_staging_entry_is_never_described_as_moved_from_the_public_name(box):
    sync = box.fsync
    replacement = Entry(4, DATA)
    stage = {}

    def substitute(handle):
        sync(handle)
        if not stage:
            name, = box.names
            assert name.suffix == ".tmp"
            box.names[name] = replacement
            stage[name] = replacement

    box.fsync = substitute
    with pytest.raises(StudioError) as failure:
        write(box)
    assert failure.value.code == "token_file"
    assert box.names == stage and not box.moves and replacement.data == DATA
    assert_recovery(failure.value, *stage)
    assert str(failure.value).count(str(next(iter(stage)))) == 1


@pytest.mark.parametrize("change", ["stable", "replace", "rewrite"])
def test_public_identity_checked_through_prior_retirement(box, change):
    unlink = box.unlink
    other = Entry(4, DATA)
    retired = []

    def settle(path):
        earlier = box.names[path] is box.previous
        unlink(path)
        if earlier:
            retired.append(path)
            assert box.names[TARGET] is box.direct
            if change == "replace":
                box.names[TARGET] = other
            elif change == "rewrite":
                box.direct.data = b"edited"

    box.unlink = settle
    if change == "stable":
        identity = write(box, prior=True)
        assert identity == (1, box.direct.number)
    else:
        with pytest.raises(StudioError) as failure:
            write(box, prior=True)
        assert failure.value.code == "token_file"
        assert str(retired[0]) not in str(failure.value)
    assert retired == [box.moves[0][1]]
    assert box.names == {TARGET: other if change == "replace" else box.direct}
    assert box.names[TARGET].data == (b"edited" if change == "rewrite" else DATA)
