"""Distinguish losing a destination claim from a later error with the same errno."""
from __future__ import annotations

import errno
import re
from collections import Counter
from itertools import count
from types import SimpleNamespace

import pytest

from dgx_monarch.studio import private_file, sign_in
from dgx_monarch.studio.contracts import StudioError
from test_studio_publication_interrupts import ObservedDirectory, report, write
from test_studio_publication_recovery import DATA, TARGET, Entry, publish

TAKEN = "Destination occupied."
DIRECT = ("write", "sync", "close")
CLEANUP = ("retained", "removed", "unknown")
OTHER_ERRORS = ("stage", *DIRECT, *CLEANUP, "published", "verify")


class Sink:
    def __init__(self):
        self.text = ""
        self.broken = False
        self.flushes = 0

    def write(self, text):
        self.text += text
        return len(text)

    def flush(self):
        self.flushes += 1
        if self.broken:
            raise BrokenPipeError(errno.EPIPE, "Closed stream")


class CollisionDirectory(ObservedDirectory):
    def __init__(self, point):
        super().__init__()
        self.point = point
        self.fault = FileExistsError(errno.EEXIST, "File exists")
        self.occupant = Entry(3, b"other-data")
        self.substitute = False
        self.stage = self.staged = self.writer = None
        self.failed = []
        self.unverified = []
        self.out, self.err = Sink(), Sink()

    def fail(self, name):
        self.failed.append(name)
        raise self.fault

    def claim(self, path):
        assert path not in self.names
        self.names[path] = self.occupant
        self.fail(path)

    def open(self, path, flags, mode=None):
        creating = flags & self.O_CREAT
        if creating:
            assert flags & self.O_EXCL and flags & self.O_NOFOLLOW and mode == 0o600
            if path.suffix == ".tmp":
                self.stage = path
                if self.point == "stage":
                    self.claim(path)
            if path.suffix == ".old" and self.point == "reserve":
                self.claim(path)
            if path == TARGET and self.point == "open":
                self.claim(path)
        handle = super().open(path, flags, mode)
        if creating and path == TARGET:
            self.writer = handle
        if creating and path == self.stage:
            self.staged = self.handles[handle]
        return handle

    def link(self, source, destination, *, follow_symlinks=True):
        if source == self.stage and self.point == "link":
            assert destination == TARGET and self.names[source] is self.staged
            self.claim(destination)
        if source == self.stage and self.point == "published":
            assert destination == TARGET and destination not in self.names
            self.names[destination] = self.names[source]
            return
        super().link(source, destination, follow_symlinks=follow_symlinks)

    def late_failure(self):
        assert self.names[TARGET] is self.direct
        if self.substitute:
            self.occupant.data = self.direct.data
            self.names[TARGET] = self.occupant
        self.fail(TARGET)

    def write(self, handle, view):
        if self.point == "write" and handle == self.writer and self.direct.data:
            self.late_failure()
        return super().write(handle, view)

    def fsync(self, handle):
        if self.point == "sync" and handle == self.writer:
            self.late_failure()
        super().fsync(handle)

    def close(self, handle):
        super().close(handle)
        if self.point == "close" and handle == self.writer:
            self.late_failure()

    def unlink(self, path):
        assert path != TARGET
        if self.point in CLEANUP and (path == self.stage or self.stage is None):
            if self.point == "removed":
                super().unlink(path)
            self.fail(path)
        if self.point == "published" and path == self.stage:
            super().unlink(path)
            self.fail(path)
        if self.point == "retire" and self.names[path] is self.previous:
            self.fail(path)
        super().unlink(path)

    def lstat(self, path):
        if self.point == "unknown" and path in self.failed:
            self.unverified.append(path)
            raise OSError(errno.EIO, "Observation failed")
        if self.point == "verify" and path == TARGET and self.direct is not None and self.stage not in self.names:
            self.fail(path)
        return super().lstat(path)


@pytest.fixture
def box(monkeypatch, point):
    directory = CollisionDirectory(point)
    serial = count()
    monkeypatch.setattr(private_file, "os", directory)
    monkeypatch.setattr(sign_in, "os", directory)
    monkeypatch.setattr(sign_in, "sys", SimpleNamespace(stderr=directory.err, stdout=directory.out))
    monkeypatch.setattr(private_file, "secrets", SimpleNamespace(token_hex=lambda n: f"{next(serial):0{2*n}x}"))
    yield directory
    assert not directory.handles and not directory.positions
    assert len(set(directory.opened)) == len(directory.opened)
    assert Counter(directory.closed) == Counter(directory.opened)
    assert directory.out.text == ""


def check_redaction(text):
    for value in (DATA.decode("ascii"), "before", "other-data"):
        assert value not in text


@pytest.mark.parametrize("point", ["link", "open"])
@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("caller", ["private", "sign_in"])
def test_only_the_destination_claim_refuses_an_occupant(box, point, prior, caller):
    if caller == "sign_in":
        with pytest.raises(StudioError) as refused:
            write(box, prior=prior)
        assert refused.value.code == "token_file" and str(refused.value) == TAKEN
        error = refused.value.__cause__
    else:
        with pytest.raises(private_file.EntryChanged if prior else FileExistsError) as failure:
            publish(box, prior)
        error = failure.value
    if prior:
        assert isinstance(error, private_file.EntryChanged)
        assert error.__context__ is box.fault or error.__cause__ is box.fault
    else:
        assert error is box.fault
    assert box.failed == [TARGET] and box.direct is None
    assert box.names == {TARGET: box.occupant} and box.occupant.data == b"other-data"
    assert box.previous.data == b"before" and box.staged.data == DATA
    assert box.err.text == ""
    check_redaction(report(error))


def check_disposition(box, prior, text):
    expected = {}
    assert box.previous.data == b"before"
    if box.point == "reserve":
        reserved, = box.failed
        assert prior and not box.moves and box.direct is None
        assert reserved.suffix == ".old" and box.occupant.data == b"other-data"
        expected = {TARGET: box.previous, reserved: box.occupant}
    elif box.point == "stage":
        assert box.failed == [box.stage] and box.staged is None and box.direct is None
        assert not box.moves and box.occupant.data == b"other-data"
        expected[box.stage] = box.occupant
        if prior:
            expected[TARGET] = box.previous
    else:
        assert box.staged.data == DATA
        if box.point == "published":
            assert box.direct is None
            expected[TARGET] = box.staged
        else:
            assert box.direct.data == (DATA[:2] if box.point == "write" else DATA)
        if box.substitute:
            expected[TARGET] = box.occupant
            assert box.occupant.data == box.direct.data
        elif box.point not in ("write", "sync", "published"):
            expected[TARGET] = box.direct
        if prior:
            public, aside = box.moves[0]
            assert public == TARGET
            expected[aside] = box.previous
            assert text.count(str(aside)) == 1
        if box.point in ("retained", "unknown"):
            expected[box.stage] = box.staged
        assert text.count(str(box.stage)) == int(box.point == "retained")
        if box.point in CLEANUP or box.point == "published":
            assert box.failed == [box.stage]
        elif box.point == "retire":
            assert box.failed == [box.moves[0][1]]
        else:
            assert box.failed == [TARGET]
    assert box.names == expected
    assert box.unverified == ([box.stage] if box.point == "unknown" else [])
    if box.point == "unknown":
        assert "could not verify" in text.lower()


@pytest.mark.parametrize("caller", ["private", "sign_in"])
@pytest.mark.parametrize("point,prior,substitute", [
    *((point, prior, False) for point in OTHER_ERRORS for prior in (False, True)),
    *((point, prior, True) for point in DIRECT for prior in (False, True)),
    ("retire", True, False),
    ("reserve", True, False),
])
def test_other_file_exists_errors_preserve_the_first_failure(box, caller, point, prior, substitute):
    box.substitute = substitute
    with pytest.raises((OSError, StudioError)) as failure:
        if caller == "sign_in":
            write(box, prior=prior)
        else:
            publish(box, prior)
    error = failure.value
    if caller == "private":
        assert error is box.fault
    else:
        assert isinstance(error, StudioError) and error.__cause__ is box.fault
        assert "Studio could not confirm the private file write (EEXIST)." in str(error)
    assert box.fault.errno == errno.EEXIST
    assert "File exists" in report(box.fault)
    text = report(error)
    check_disposition(box, prior, text)
    assert box.err.text == ""
    check_redaction(text)
    assert TAKEN not in text


class EarlierFailure(Exception):
    """Cleanup runs while this error is in flight."""


@pytest.mark.parametrize("point", CLEANUP)
@pytest.mark.parametrize("broken", [False, True])
@pytest.mark.parametrize("caller", ["matching", "identity"])
def test_cleanup_reports_only_observed_entries_and_preserves_unwinding(box, point, broken, caller):
    box.names[TARGET] = box.previous
    box.fault = FileExistsError(errno.EEXIST, "before")
    box.err.broken = broken
    original = EarlierFailure()
    with pytest.raises(EarlierFailure) as caught:
        try:
            raise original
        finally:
            if caller == "matching":
                removed = sign_in.remove_matching(TARGET, re.compile("before"))
            else:
                removed = sign_in.remove_private_file(TARGET, (1, box.previous.number), box.previous.data)
    assert caught.value is original and removed is False
    (public, aside), = box.moves
    assert public == TARGET and box.failed == [aside]
    assert box.names == ({} if point == "removed" else {aside: box.previous})
    assert box.previous.data == b"before"
    assert box.unverified == ([aside] if point == "unknown" else [])
    assert box.err.flushes == 1 and str(TARGET) in box.err.text
    assert box.err.text.count(str(aside)) == int(point == "retained")
    if point == "unknown":
        assert "could not verify" in box.err.text.lower()
    check_redaction(box.err.text)
