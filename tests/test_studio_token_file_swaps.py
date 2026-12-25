"""A token file or sign-in page is replaced or removed only while it is still the file Studio read.

Each test puts another program's write at one moment of the companion's
work: the fsync of the new file, the check of the old entry, or just before
or after the old entry moves aside. The other program's file must stay at
the path, or, when the path was taken again, at the private name the
refusal gives; nothing else is left in the folder.
"""
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from dgx_monarch.studio import __main__ as companion
from dgx_monarch.studio import sign_in, token_record, unit_state
from dgx_monarch.studio.contracts import StudioError

TOKEN_A = "A" * 43 + "\n"
TOKEN_B = "B" * 43 + "\n"
THEIRS = "someone else's file\n"
THIRD = "a third program's file\n"


def private(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / name
    folder.mkdir(mode=0o700)
    return folder


def earlier_token(folder: Path) -> Path:
    target = folder / "tok"
    target.write_text(TOKEN_A)
    target.chmod(0o600)
    return target


def put(target: Path, text: str) -> None:
    """Another program publishes its own file at target, as an editor saving it would."""
    other = target.parent / ".other-program"
    other.write_text(text)
    os.replace(other, target)


def at_first_fsync(monkeypatch, action) -> None:
    real, done = os.fsync, []

    def racing(fd):
        real(fd)
        if not done:
            done.append(True)
            action()

    monkeypatch.setattr(os, "fsync", racing)


def around_the_move(monkeypatch, target: Path, *, before=None, after=None) -> None:
    """Run before just ahead of the move of target's entry aside, and after just behind it."""
    real = os.rename

    def racing(source, destination, *args, **kwargs):
        moving = Path(source) == target
        if moving and before:
            before()
        result = real(source, destination, *args, **kwargs)
        if moving and after:
            after()
        return result

    monkeypatch.setattr(os, "rename", racing)


def replace_token(state: Path, target: Path, text: str = TOKEN_B) -> tuple[int, int]:
    return sign_in.write_private_file(target, text, state, earlier=sign_in.EARLIER_TOKEN,
                                      taken=sign_in.TOKEN_FILE_TAKEN)


def test_a_fresh_path_another_program_fills_during_the_write_is_kept(tmp_path, monkeypatch):
    state, folder = private(tmp_path, "state"), private(tmp_path, "secrets")
    target = folder / "tok"
    at_first_fsync(monkeypatch, lambda: put(target, THEIRS))
    with pytest.raises(StudioError):
        sign_in.write_private_file(target, TOKEN_A, state, earlier=token_record.NOTHING,
                                   taken=sign_in.TOKEN_FILE_TAKEN)
    assert target.read_text() == THEIRS
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]


def test_replacing_an_earlier_token_keeps_a_file_another_program_put_there(tmp_path, monkeypatch):
    state, folder = private(tmp_path, "state"), private(tmp_path, "secrets")
    target = earlier_token(folder)
    at_first_fsync(monkeypatch, lambda: put(target, THEIRS))
    with pytest.raises(StudioError) as refused:
        replace_token(state, target)
    assert str(refused.value) == sign_in.TOKEN_FILE_TAKEN
    assert target.read_text() == THEIRS
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]


def test_replacing_an_earlier_token_keeps_it_when_another_program_rewrote_it_in_place(tmp_path, monkeypatch):
    state, folder = private(tmp_path, "state"), private(tmp_path, "secrets")
    target = earlier_token(folder)
    at_first_fsync(monkeypatch, lambda: target.write_text(THEIRS))  # same inode, new bytes
    with pytest.raises(StudioError):
        replace_token(state, target)
    assert target.read_text() == THEIRS
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]


def test_replacing_keeps_a_file_put_there_after_the_earlier_one_was_checked(tmp_path, monkeypatch):
    state, folder = private(tmp_path, "state"), private(tmp_path, "secrets")
    target = earlier_token(folder)
    around_the_move(monkeypatch, target, before=lambda: put(target, THEIRS))
    with pytest.raises(StudioError):
        replace_token(state, target)
    assert target.read_text() == THEIRS
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]


def test_a_file_that_takes_the_path_after_the_earlier_token_moved_is_kept(tmp_path, monkeypatch):
    state, folder = private(tmp_path, "state"), private(tmp_path, "secrets")
    target = earlier_token(folder)
    around_the_move(monkeypatch, target, after=lambda: put(target, THIRD))
    with pytest.raises(StudioError) as refused:
        replace_token(state, target)
    assert str(refused.value) == sign_in.TOKEN_FILE_TAKEN
    assert target.read_text() == THIRD
    # The earlier token belonged to a launch that ended; it goes, and so does the new file.
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]


def test_a_moved_file_that_cannot_go_back_stays_at_the_name_the_refusal_gives(tmp_path, monkeypatch):
    state, folder = private(tmp_path, "state"), private(tmp_path, "secrets")
    target = earlier_token(folder)
    around_the_move(monkeypatch, target, before=lambda: put(target, THEIRS), after=lambda: put(target, THIRD))
    with pytest.raises(StudioError) as refused:
        replace_token(state, target)
    assert target.read_text() == THIRD
    kept = [p for p in folder.iterdir() if p.name != "tok"]
    assert len(kept) == 1 and kept[0].read_text() == THEIRS
    assert str(refused.value) == (f"{sign_in.TOKEN_FILE_TAKEN} Studio moved that file to {kept[0]} "
                                  "and could not put it back.")


def test_without_hard_links_a_replacement_still_works_and_a_moved_file_is_named(tmp_path, monkeypatch):
    state, folder = private(tmp_path, "state"), private(tmp_path, "secrets")
    target = earlier_token(folder)

    def no_links(*_args, **_kwargs):
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    identity = replace_token(state, target)
    info = os.lstat(target)
    assert target.read_text() == TOKEN_B and (info.st_dev, info.st_ino) == identity
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]
    around_the_move(monkeypatch, target, before=lambda: put(target, THEIRS))
    with pytest.raises(StudioError) as refused:
        replace_token(state, target, "C" * 43 + "\n")
    kept = [p for p in folder.iterdir() if p.name != "tok"]
    assert not target.exists() and len(kept) == 1 and kept[0].read_text() == THEIRS
    assert str(kept[0]) in str(refused.value)


def test_without_hard_links_a_file_found_before_the_move_is_never_moved(tmp_path, monkeypatch):
    state, folder = private(tmp_path, "state"), private(tmp_path, "secrets")
    target = earlier_token(folder)

    def no_links(*_args, **_kwargs):
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    at_first_fsync(monkeypatch, lambda: put(target, THEIRS))
    with pytest.raises(StudioError) as refused:
        replace_token(state, target)
    assert str(refused.value) == sign_in.TOKEN_FILE_TAKEN
    assert target.read_text() == THEIRS
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]


def test_a_replacement_that_cannot_publish_puts_the_earlier_token_back(tmp_path, monkeypatch):
    state, folder = private(tmp_path, "state"), private(tmp_path, "secrets")
    target = earlier_token(folder)
    real = os.link

    def failing_publish(source, destination, *args, **kwargs):
        if str(source).endswith(".tmp"):
            raise OSError(errno.EIO, "Input/output error")
        return real(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "link", failing_publish)
    with pytest.raises(OSError) as failed:
        replace_token(state, target)
    assert failed.value.errno == errno.EIO
    assert target.read_text() == TOKEN_A
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]


def test_a_replacement_whose_earlier_token_went_away_writes_a_fresh_file(tmp_path, monkeypatch):
    state, folder = private(tmp_path, "state"), private(tmp_path, "secrets")
    target = earlier_token(folder)
    at_first_fsync(monkeypatch, target.unlink)
    identity = replace_token(state, target)
    info = os.lstat(target)
    assert target.read_text() == TOKEN_B and (info.st_dev, info.st_ino) == identity
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]


def test_shutdown_removal_keeps_a_file_substituted_after_its_check(tmp_path, monkeypatch):
    folder = private(tmp_path, "secrets")
    target = earlier_token(folder)
    info = os.lstat(target)
    real = os.lstat

    def racing(path, *args, **kwargs):
        result = real(path, *args, **kwargs)
        if Path(path) == target:
            put(target, THEIRS)
        return result

    monkeypatch.setattr(os, "lstat", racing)
    companion._remove_private_file(target, (info.st_dev, info.st_ino), TOKEN_A)
    monkeypatch.undo()
    assert target.read_text() == THEIRS
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]


def test_shutdown_removal_keeps_a_file_rewritten_in_place_after_its_check(tmp_path, monkeypatch):
    folder = private(tmp_path, "secrets")
    target = earlier_token(folder)
    info = os.lstat(target)
    real, done = os.lstat, []

    def racing(path, *args, **kwargs):
        result = real(path, *args, **kwargs)
        if Path(path) == target and not done:
            done.append(True)
            target.write_text(THEIRS)  # same inode, new bytes
        return result

    monkeypatch.setattr(os, "lstat", racing)
    companion._remove_private_file(target, (info.st_dev, info.st_ino), TOKEN_A)
    monkeypatch.undo()
    assert target.read_text() == THEIRS
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]


def test_shutdown_removal_takes_its_own_file_and_names_one_it_could_not_put_back(tmp_path, monkeypatch, capsys):
    folder = private(tmp_path, "secrets")
    target = earlier_token(folder)
    info = os.lstat(target)
    companion._remove_private_file(target, (info.st_dev, info.st_ino), TOKEN_A)
    assert list(folder.iterdir()) == []
    target = earlier_token(folder)
    info = os.lstat(target)
    around_the_move(monkeypatch, target, before=lambda: put(target, THEIRS), after=lambda: put(target, THIRD))
    companion._remove_private_file(target, (info.st_dev, info.st_ino), TOKEN_A)
    kept = [p for p in folder.iterdir() if p.name != "tok"]
    assert target.read_text() == THIRD and len(kept) == 1 and kept[0].read_text() == THEIRS
    assert capsys.readouterr().err == (f"Studio moved a file it did not write from {target} to {kept[0]} "
                                       "and could not put it back.\n")


@pytest.mark.parametrize("caller", ["down", "start"])
def test_a_leftover_removal_names_a_file_it_could_not_put_back(tmp_path, monkeypatch, capsys, caller):
    """``dgxm studio down`` (remove_leftovers) and a start (remove_matching on a killed start's file) both
    print the exit removal's one line for another program's file they moved aside and could not put back."""
    state = private(tmp_path, "state")
    (state / unit_state.LOCK_FILE).write_text("")  # a lock no companion holds, as after down
    target = state / sign_in.OWNER_FILE
    target.write_text(TOKEN_A)
    target.chmod(0o600)
    around_the_move(monkeypatch, target, before=lambda: put(target, THEIRS), after=lambda: put(target, THIRD))
    if caller == "down":
        assert unit_state.remove_leftovers(state) == []
    else:
        assert sign_in.remove_matching(target, sign_in.EARLIER_TOKEN) is False
    monkeypatch.undo()
    [kept] = [p for p in state.iterdir() if p.name.startswith(".owner-token.")]
    assert target.read_text() == THIRD and kept.read_text() == THEIRS
    assert capsys.readouterr().err == (f"Studio moved a file it did not write from {target} to {kept} "
                                       "and could not put it back.\n")


def test_a_leftover_removal_that_puts_the_file_back_says_nothing(tmp_path, monkeypatch, capsys):
    state = private(tmp_path, "state")
    (state / unit_state.LOCK_FILE).write_text("")  # a lock no companion holds, as after down
    target = state / sign_in.OWNER_FILE
    target.write_text(TOKEN_A)
    target.chmod(0o600)
    around_the_move(monkeypatch, target, before=lambda: put(target, THEIRS))
    assert unit_state.remove_leftovers(state) == []
    assert target.read_text() == THEIRS and capsys.readouterr().err == ""


def test_a_killed_starts_leftover_is_removed_only_while_it_is_the_file_read(tmp_path, monkeypatch):
    folder = private(tmp_path, "state")
    target = earlier_token(folder)
    around_the_move(monkeypatch, target, before=lambda: put(target, THEIRS))
    assert sign_in.remove_matching(target, sign_in.EARLIER_TOKEN) is False
    assert target.read_text() == THEIRS
    assert sorted(p.name for p in folder.iterdir()) == ["tok"]
