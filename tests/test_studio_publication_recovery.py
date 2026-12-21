"""Exercise failed direct publication when the directory has no hard links."""
from __future__ import annotations

import errno
import os
import stat
from dataclasses import dataclass
from itertools import count
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest

from dgx_monarch.studio import private_file

TARGET = PurePosixPath("box/item")
DATA = b"abcdef"


@dataclass(eq=False)
class Entry:
    number: int
    data: bytes = b""

    def metadata(self):
        return SimpleNamespace(st_dev=1, st_ino=self.number, st_uid=7,
                               st_mode=stat.S_IFREG | 0o600, st_size=len(self.data))


class Directory:
    """An open handle keeps referring to the entry it opened after a name changes."""

    O_CREAT, O_EXCL, O_WRONLY = os.O_CREAT, os.O_EXCL, os.O_WRONLY
    O_RDONLY, O_NONBLOCK = os.O_RDONLY, os.O_NONBLOCK
    O_NOFOLLOW, O_CLOEXEC = os.O_NOFOLLOW, os.O_CLOEXEC

    def __init__(self):
        self.names = {}
        self.previous = Entry(2, b"before")
        self.handles = {}
        self.positions = {}
        self.ids = count(10)
        self.direct = None
        self.failed_at = None
        self.intervene = None
        self.synced = []

    def getuid(self):
        return 7

    def open(self, path, flags, mode=None):
        assert flags & os.O_NOFOLLOW
        if flags & os.O_CREAT:
            assert flags & os.O_EXCL and flags & os.O_WRONLY and mode == 0o600
            if path in self.names:
                raise FileExistsError
            self.names[path] = Entry(next(self.ids))
            if path == TARGET:
                self.direct = self.names[path]
        elif path not in self.names:
            raise FileNotFoundError
        handle = next(self.ids)
        self.handles[handle] = self.names[path]
        self.positions[handle] = 0
        return handle

    def close(self, handle):
        del self.handles[handle], self.positions[handle]

    def fchmod(self, handle, mode):
        assert handle in self.handles and mode == 0o600

    def fstat(self, handle):
        return self.handles[handle].metadata()

    def lstat(self, path):
        if path not in self.names:
            raise FileNotFoundError
        return self.names[path].metadata()

    def read(self, handle, size):
        start = self.positions[handle]
        data = self.handles[handle].data[start:start + size]
        self.positions[handle] += len(data)
        return data

    def write(self, handle, view):
        entry = self.handles[handle]
        if entry is self.direct and self.failed_at == "write" and entry.data:
            self.intervene(entry)
            raise OSError(errno.ENOSPC, "Full")
        chunk = bytes(view[:2])
        entry.data += chunk
        return len(chunk)

    def fsync(self, handle):
        entry = self.handles[handle]
        if entry is self.direct and self.failed_at == "sync":
            self.intervene(entry)
            raise OSError(errno.EIO, "Sync failed")
        self.synced.append(entry)

    def link(self, source, destination, *, follow_symlinks=True):
        assert source in self.names and destination == TARGET
        raise OSError(errno.EOPNOTSUPP, "Links unavailable")

    def rename(self, source, destination):
        if destination in self.names:
            assert self.names[destination].data == b""
        self.names[destination] = self.names.pop(source)

    def unlink(self, path):
        if path not in self.names:
            raise FileNotFoundError
        del self.names[path]


@pytest.fixture
def directory(monkeypatch):
    directory = Directory()
    names = count()
    monkeypatch.setattr(private_file, "os", directory)
    monkeypatch.setattr(private_file, "secrets", SimpleNamespace(token_hex=lambda n: f"{next(names):0{2*n}x}"))
    return directory


def publish(directory, previous):
    if previous:
        directory.names[TARGET] = directory.previous
        return private_file.swap_private(TARGET, DATA, (1, 2), b"before")
    return private_file.create_private(TARGET, DATA)


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("failure,prefix,code", [("write", DATA[:2], errno.ENOSPC), ("sync", DATA, errno.EIO)])
@pytest.mark.parametrize("change", ["replace", "identical", "rewrite", "unchanged"])
def test_direct_failure_preserves_another_writers_entry(directory, previous, failure, prefix, code, change):
    interrupted = []
    other = Entry(3, prefix if change == "identical" else b"x" * len(prefix))

    def intervene(entry):
        assert directory.names[TARGET] is entry and entry.data == prefix
        interrupted.append(entry)
        if change == "rewrite":
            entry.data = other.data
        elif change != "unchanged":
            directory.names[TARGET] = other

    directory.failed_at = failure
    directory.intervene = intervene
    with pytest.raises(OSError) as error:
        publish(directory, previous)
    assert error.value.errno == code
    assert interrupted == [directory.direct]
    assert not directory.handles
    remaining = directory.names.copy()
    if previous:
        original, = (name for name, entry in remaining.items() if entry is directory.previous)
        assert remaining.pop(original).data == b"before"
        if original != TARGET:
            assert str(original) in str(error.value)
    if change == "unchanged":
        assert not remaining
    elif change == "rewrite":
        assert list(remaining.values()) == [directory.direct]
        assert directory.direct.data == other.data
    else:
        assert remaining == {TARGET: other}
        assert other.data == (prefix if change == "identical" else b"x" * len(prefix))


@pytest.mark.parametrize("previous", [False, True])
def test_direct_success_returns_the_synced_destination_identity(directory, previous):
    identity = publish(directory, previous)
    assert directory.names == {TARGET: directory.direct}
    assert directory.direct.data == DATA
    assert identity == (1, directory.direct.number)
    assert directory.synced[-1] is directory.direct
    assert not directory.handles


def test_collision_before_direct_open_retires_the_dead_previous_entry(directory):
    other = Entry(3, b"other")
    link = directory.link

    def collide(source, destination, **kwargs):
        if source.suffix == ".tmp":
            directory.names[TARGET] = other
        link(source, destination, **kwargs)

    directory.link = collide
    with pytest.raises(private_file.EntryChanged):
        publish(directory, True)
    assert directory.direct is None
    assert directory.names == {TARGET: other}
    assert other.data == b"other"
    assert not directory.handles


@pytest.mark.parametrize("interrupt", [False, True])
def test_direct_write_without_progress_stops_and_cleans_its_prefix(directory, interrupt):
    write = directory.write
    stopped = []

    def stop(handle, view):
        if directory.handles[handle] is directory.direct and directory.direct.data:
            assert not stopped, "retried a write that did not make progress"
            stopped.append(directory.direct.data)
            if interrupt:
                raise KeyboardInterrupt
            return 0
        return write(handle, view)

    directory.write = stop
    with pytest.raises(KeyboardInterrupt if interrupt else OSError):
        publish(directory, False)
    assert stopped == [DATA[:2]]
    assert not directory.names and not directory.handles


def test_cleanup_checks_the_entry_after_the_move_and_names_what_it_keeps(directory):
    other = Entry(3, DATA)
    rename = directory.rename

    def intervene(source, destination):
        if source == TARGET:
            directory.names[source] = other
        rename(source, destination)

    directory.rename = intervene
    directory.failed_at = "sync"
    directory.intervene = lambda entry: None
    with pytest.raises(OSError) as failure:
        publish(directory, False)
    assert failure.value.errno == errno.EIO
    kept, = directory.names
    assert directory.names[kept] is other and other.data == DATA
    assert kept != TARGET and str(kept) in str(failure.value)
    assert not directory.handles


@pytest.mark.parametrize("rewrite", [False, True])
def test_successful_sync_alone_cannot_confirm_publication(directory, rewrite):
    sync = directory.fsync
    other = Entry(3, DATA)

    def replace(handle):
        sync(handle)
        if directory.handles[handle] is directory.direct:
            if rewrite:
                directory.direct.data = b"edited"
            else:
                directory.names[TARGET] = other

    directory.fsync = replace
    with pytest.raises(private_file.EntryChanged):
        publish(directory, False)
    assert directory.names == {TARGET: directory.direct if rewrite else other}
    assert directory.names[TARGET].data == (b"edited" if rewrite else DATA)
    assert not directory.handles


def test_close_error_cannot_discard_a_replacement_or_the_previous_file(directory):
    close = directory.close
    other = Entry(3, DATA)

    def fail(handle):
        direct = directory.handles[handle] is directory.direct
        close(handle)
        if direct:
            directory.names[TARGET] = other
            raise OSError(errno.EIO, "Close failed")

    directory.close = fail
    with pytest.raises(OSError) as failure:
        publish(directory, True)
    assert failure.value.errno == errno.EIO
    kept, = (name for name in directory.names if name != TARGET)
    assert directory.names == {TARGET: other, kept: directory.previous}
    assert str(kept) in str(failure.value)
    assert not directory.handles


def test_staging_name_reuse_refuses_publication_without_discarding_the_replacement(directory):
    sync = directory.fsync
    replacement = Entry(4, DATA)

    def replace_stage(handle):
        sync(handle)
        stage, = directory.names
        directory.names[stage] = replacement

    directory.fsync = replace_stage
    with pytest.raises(private_file.EntryChanged) as changed:
        publish(directory, False)
    stage, = directory.names
    assert stage != TARGET and directory.names[stage] is replacement
    assert str(stage) in str(changed.value)
    assert not directory.handles


def test_failed_link_preserves_the_original_on_successful_restore(directory):
    def fail_then_restore(source, destination, **kwargs):
        if source.suffix == ".tmp":
            raise OSError(errno.EIO, "Publication failed")
        assert destination not in directory.names
        directory.names[destination] = directory.names[source]

    directory.link = fail_then_restore
    with pytest.raises(OSError) as failure:
        publish(directory, True)
    assert failure.value.errno == errno.EIO
    assert directory.names == {TARGET: directory.previous}
    assert directory.previous.data == b"before"
    assert not directory.handles


@pytest.mark.parametrize("fail_unlink", [False, True])
def test_prior_entry_survives_a_late_publication_failure(directory, fail_unlink):
    unlink = directory.unlink
    replacement = Entry(3, DATA)

    def settle(path):
        if path.suffix == ".tmp":
            directory.names[TARGET] = replacement
            if fail_unlink:
                raise OSError(errno.EIO, "Cleanup failed")
        unlink(path)

    directory.unlink = settle
    with pytest.raises(OSError if fail_unlink else private_file.EntryChanged) as failure:
        publish(directory, True)
    assert directory.names[TARGET] is replacement
    prior, = (name for name, entry in directory.names.items() if entry is directory.previous)
    assert str(prior) in str(failure.value)
    assert directory.previous.data == b"before"
    if fail_unlink:
        stage, = (name for name in directory.names if name.suffix == ".tmp")
        assert str(stage) in str(failure.value)
    assert len(directory.names) == (3 if fail_unlink else 2)
    assert not directory.handles
