"""Check the companion's shutdown callbacks with an in-memory directory."""
from __future__ import annotations

import errno
import re
from collections import Counter
from contextlib import ExitStack
from itertools import count
from types import SimpleNamespace

import pytest

from dgx_monarch.studio import __main__ as companion
from dgx_monarch.studio import private_file, sign_in
from test_studio_publication_interrupts import Interrupted, ObservedDirectory, report
from test_studio_publication_recovery import DATA, TARGET, Entry

TEXT = DATA.decode("ascii")
PATTERN = re.compile(re.escape(TEXT))
CALLERS = ("leftover", "exit")
MOVE_FAILURES = ("move", "foreign_move", "read", "undo", "linked")
UNLINK_FAILURES = ("unlink", "removed", "duplicate")


class ShutdownDirectory(ObservedDirectory):
    """Inject one failure at an observed filesystem call, optionally after it commits."""

    def __init__(self, point):
        super().__init__()
        self.point = point
        self.original = Entry(2, DATA)
        self.other = Entry(3, DATA)
        self.occupant = Entry(4, b"later-data")
        self.names[TARGET] = self.original
        self.failure = OSError(errno.EIO, "Storage fault")
        self.failures = []
        self.secondary = []
        self.discarded = []

    def fail(self):
        self.failures.append(self.point)
        raise self.failure

    def rename(self, source, destination):
        assert source == TARGET and self.names[TARGET] is self.original
        if self.point in ("foreign_move", "undo", "linked", "duplicate", "restored", "occupied"):
            self.names[source] = self.other
        elif self.point == "rewritten":
            self.original.data = b"edited"
        super().rename(source, destination)
        if self.point == "occupied":
            self.names[source] = self.occupant
        if self.point in ("move", "foreign_move"):
            self.fail()

    def close(self, handle):
        entry = self.handles[handle]
        super().close(handle)
        if self.point == "read" and self.failures and entry is self.original:
            self.secondary.append(handle)
            raise Interrupted("Secondary close fault")

    def read(self, handle, size):
        if self.point == "read" and self.moves and self.handles[handle] is self.original:
            self.fail()
        return super().read(handle, size)

    def link(self, source, destination, *, follow_symlinks=True):
        assert (destination, source) in self.moves and not follow_symlinks
        if destination in self.names:
            raise FileExistsError(errno.EEXIST, "Occupied")
        if self.point == "undo":
            self.fail()
        self.names[destination] = self.names[source]
        if self.point == "linked":
            self.fail()

    def unlink(self, path):
        assert path != TARGET
        if self.point in ("unlink", "duplicate"):
            self.fail()
        self.discarded.append(self.names[path])
        super().unlink(path)
        if self.point == "removed":
            self.fail()


@pytest.fixture
def directory(monkeypatch, point):
    box = ShutdownDirectory(point)
    serial = count()
    for module in (private_file, sign_in, companion):
        monkeypatch.setattr(module, "os", box)
    monkeypatch.setattr(private_file, "secrets", SimpleNamespace(token_hex=lambda n: f"{next(serial):0{2*n}x}"))
    yield box
    assert box.opened and len(set(box.opened)) == len(box.opened)
    assert Counter(box.closed) == Counter(box.opened)
    assert not box.handles and not box.positions


def check_entries(box):
    (source, aside), = box.moves
    assert source == TARGET and aside != TARGET
    assert box.original.data == (b"edited" if box.point == "rewritten" else DATA)
    assert box.other.data == DATA and box.occupant.data == b"later-data"
    remaining = {}
    discarded = []
    if box.point in ("success", "removed"):
        discarded.append(box.original)
    elif box.point in ("restored", "rewritten"):
        restored = box.original if box.point == "rewritten" else box.other
        remaining[TARGET] = restored
        discarded.append(restored)
    elif box.point in ("move", "read", "unlink"):
        remaining[aside] = box.original
    else:
        remaining[aside] = box.other
        if box.point in ("linked", "duplicate"):
            remaining[TARGET] = box.other
        elif box.point == "occupied":
            remaining[TARGET] = box.occupant
    assert box.names == remaining
    assert box.discarded == discarded
    return aside


def check_output(capsys, caplog, *errors):
    captured = capsys.readouterr()
    assert captured.out == ""
    visible = "\n".join([captured.err, caplog.text, *(report(error) for error in errors)])
    for content in (TEXT, "edited", "later-data"):
        assert content not in visible
    return captured.err


def clean_up(caller, directory):
    if caller == "leftover":
        return sign_in.remove_matching(TARGET, PATTERN)
    return companion._remove_private_file(TARGET, (1, directory.original.number), TEXT)


@pytest.mark.parametrize("caller", CALLERS)
@pytest.mark.parametrize("point", ["success", "restored", "rewritten", "occupied"])
def test_shutdown_removes_only_its_own_entry(directory, caller, point, capsys, caplog):
    result = clean_up(caller, directory)
    expected = (point == "success") if caller == "leftover" else None
    assert result is expected
    aside = check_entries(directory)
    output = check_output(capsys, caplog)
    if point == "occupied":
        assert str(TARGET) in output and output.count(str(aside)) == 1
    else:
        assert output == ""


@pytest.mark.parametrize("point", MOVE_FAILURES)
@pytest.mark.parametrize("interrupt", [False, True])
def test_take_aside_preserves_the_first_failure_and_surviving_name(directory, point, interrupt, capsys, caplog):
    if interrupt:
        directory.failure = Interrupted("Storage fault")
    first = directory.failure
    with pytest.raises(type(first)) as caught:
        private_file.take_aside(TARGET, (1, directory.original.number), DATA)
    assert caught.value is first
    assert directory.failures == [point]
    assert len(directory.secondary) == int(point == "read")
    aside = check_entries(directory)
    assert "Storage fault" in report(first)
    assert report(first).count(str(aside)) == 1
    check_output(capsys, caplog, first)


class ShutdownError(Exception):
    """The exception already being unwound when cleanup begins."""


@pytest.mark.parametrize("caller", CALLERS)
@pytest.mark.parametrize("point", MOVE_FAILURES + UNLINK_FAILURES)
@pytest.mark.parametrize("unwinding", [False, True])
def test_shutdown_reports_the_storage_failure(directory, caller, point, unwinding, capsys, caplog):
    original = ShutdownError("Shutdown in progress")
    results = []

    def remove():
        results.append(clean_up(caller, directory))

    if unwinding:
        with pytest.raises(ShutdownError) as caught, ExitStack() as cleanup:
            cleanup.callback(remove)
            raise original
        assert caught.value is original
    else:
        remove()
    assert results == ([False] if caller == "leftover" else [None])
    assert directory.failures == [point]
    assert len(directory.secondary) == int(point == "read")
    aside = check_entries(directory)
    output = check_output(capsys, caplog, original, directory.failure)
    assert "Storage fault" in output
    if point == "removed":
        assert str(TARGET) in output and str(aside) not in output
    else:
        assert output.count(str(aside)) == 1
        assert any(word in output.lower() for word in ("retained", "kept", "left", "remains"))
    assert "could not put it back" not in output
