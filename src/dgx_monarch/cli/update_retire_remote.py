"""Host-side retirement of release slots after a finalized verified update.

Shipped after the text of ``update_installation_remote`` and of
``update_retire_proof`` and run in that isolated helper's own globals
(``update_installation.retire_script``), under the lifecycle lock, which every update, setup and lifecycle command takes. It does
not take the Worker generation lock: a Worker that restarts meanwhile must
still pass its start check, and it starts from the kept slot. Stdlib only,
Python 3.9.
"""
from __future__ import annotations

import base64
import errno
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Shipped, this text runs in the globals of these two; in the package it imports them.
installation: Any
proof: Any
installation, proof = ((sys.modules["__main__"],) * 2 if __name__ == "__main__" else (
    importlib.import_module(name, __package__) for name in (".update_installation_remote", ".update_retire_proof")))

RELEASE_NAME = re.compile(r"u-[0-9a-f]{12}-[0-9a-f]{16}|s-[0-9a-f]{16}-[1-9][0-9]*")
RETIRING = ".retiring-"
RETIRE_BUDGET_S = 120.0  # no new removal starts after this; the call allows twice as long
SETTLE_S = 0.1  # a process that is starting or ending refuses inspection for a moment; it is read once more after this
RETIRE_PROC = Path("/proc")  # tests point it at the processes they started


def running_source(unit: Path) -> str | None:
    """The source path the running Worker imports from, read as ``snapshot`` reads it; None when stopped.

    Stopped is what the manager says of a stopped unit. An answer without a
    process that does not say so, as while the unit starts, raises, and so
    does a process the manager no longer names once its environment is read.
    """
    fields = installation.unit_state(unit)
    pid = fields.get("MainPID", "")
    if not re.fullmatch("0|[1-9][0-9]*", pid):
        raise ValueError("Worker process is not known")
    if pid == "0":
        if fields.get("ActiveState") not in ("inactive", "failed") or fields.get("Job") not in ("", "0"):
            raise ValueError("Worker is neither running nor stopped")
        return None
    process = RETIRE_PROC / pid
    if process.stat().st_uid != os.geteuid():
        raise ValueError("Worker owner differs")
    start = proof.parent_and_start(process)[1]
    paths = [value[len(b"PYTHONPATH="):].decode() for value in (process / "environ").read_bytes().split(b"\0")
             if value.startswith(b"PYTHONPATH=")]
    if len(paths) != 1 or not paths[0].startswith("/"):
        raise ValueError("Worker source path is ambiguous")
    if installation.unit_state(unit).get("MainPID") != pid or proof.parent_and_start(process)[1] != start:
        raise ValueError("Worker process changed while it was read")
    return paths[0].split(":")[0]


def settled_slot(base: Path, name: str) -> bool:
    """Whether a slot's own transaction is over: an update's journal finalized or compensated, a setup's closed.

    Setup writes ``closed.json`` only when its cleanup finds nothing installed,
    so a slot from a guided setup that succeeded has no closing mark and stays.
    """
    if name.startswith("u-"):
        journal = base / "transactions" / name
        marks = (("finalized", b"FINALIZED\n"), ("compensated", b"COMPENSATED\n"))
        return any(os.path.lexists(journal / mark) and installation.read(journal / mark) == content for mark, content in marks)
    closed = Path.home() / ".local/state/dgx-monarch/setup" / name / "closed.json"
    if not os.path.lexists(closed):
        return False
    record = json.loads(installation.read(closed))
    token, ordinal = name.rsplit("-", 1)
    return isinstance(record, dict) and (record.get("schema"), record.get("token"), record.get("ordinal")) == (1, token, int(ordinal))


def _arguments(process: Path) -> str:
    """A process's argument list as one text; a zombie leader shows none, so its live threads' instead."""
    raw = (process / "cmdline").read_bytes()
    if not raw.strip(b"\0"):
        try:
            tasks = list((process / "task").iterdir())
        except FileNotFoundError:
            tasks = []
        for task in tasks:
            try:
                raw += b"\0" + (task / "cmdline").read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                continue  # that thread ended meanwhile
    return raw.replace(b"\0", b" ").decode(errors="replace")


GONE = (errno.ENOENT, errno.ESRCH)    # the thread or process has ended
GATED = (errno.EACCES, errno.EPERM)   # the kernel's inspection check refused the read


def _read_sources(where: Path, note: Callable[[str], None]) -> dict[str, int]:
    """Note each path ``where``'s cwd, open files, maps and PYTHONPATH show; return the reads that failed, by errno.

    ``where`` is a process or one of its threads (``task/<tid>``). Each source
    is read on its own, so a refusal on one keeps what another showed.
    """
    failed: dict[str, int] = {}
    try:
        note(os.readlink(where / "cwd"))
    except OSError as exc:
        failed["cwd"] = exc.errno or errno.EIO
    try:
        fds = list((where / "fd").iterdir())
    except OSError as exc:
        fds, failed["fd"] = [], exc.errno or errno.EIO
    for link in fds:
        try:
            note(os.readlink(link))
        except OSError as exc:
            if exc.errno not in GONE:  # a descriptor closed meanwhile holds nothing
                failed["fd"] = exc.errno or errno.EIO
    try:
        maps = (where / "maps").read_text(errors="replace").splitlines()
    except OSError as exc:
        maps, failed["maps"] = [], exc.errno or errno.EIO
    for line in maps:
        fields = line.split(None, 5)
        if len(fields) == 6:
            note(fields[5])
    try:
        environ = (where / "environ").read_bytes().split(b"\0")
    except OSError as exc:
        environ, failed["environ"] = [], exc.errno or errno.EIO
    for value in environ:
        if value.startswith(b"PYTHONPATH="):
            for part in value[len(b"PYTHONPATH="):].decode(errors="replace").split(":"):
                if part.startswith("/"):
                    note(part)
                    note(str(Path(part).resolve()))
    return failed


def _through_threads(process: Path, note: Callable[[str], None], alive: Callable[[Path], bool]) -> str:
    """Read a process whose own reads failed through each of its threads; say how it is placed.

    A leader thread that has exited while others run answers its process's own
    reads with nothing (cwd ENOENT, environ refused, maps and arguments empty),
    while each live thread still shows its working folder, open files, maps
    and environment. A thread that has exited holds nothing, whether its entry
    says so or its reads do. Returns ``"placed"`` when the threads answered
    (what they showed is noted), ``"gated"`` when one refused a read for the
    kernel's inspection check, and ``"unknown"`` when a read failed in any
    other way, or the thread list cannot be read while the process still lives.
    """
    try:
        tasks = list((process / "task").iterdir())
    except OSError as exc:
        return "placed" if exc.errno in GONE and not alive(process) else "unknown"
    gated = False
    for task in tasks:
        try:
            if proof.stat_fields(task)[0] in ("Z", "X", "x"):
                continue
        except (OSError, IndexError):
            pass  # its own reads below say whether it is there
        errors = {error for error in _read_sources(task, note).values() if error not in GONE}
        if errors - set(GATED):
            return "unknown"
        gated = gated or bool(errors)
    return "gated" if gated else "placed"


def _described(process: Path) -> str:
    """The process id and the short name the kernel shows for it, as text safe to print."""
    try:
        name = (process / "comm").read_text(errors="replace").strip()
    except OSError:
        name = ""
    return f"{process.name} ({re.sub(r'[^A-Za-z0-9_.:+@()/ -]', '?', name)[:32] or 'unnamed'})"


def _scan_slots_in_use(releases: Path) -> tuple[dict[str, str], str | None]:
    """Return the slots this user's processes use, each with one of them, and a process that may use any.

    Each process's arguments, ``cwd``, ``fd``, ``maps`` and ``environ`` are read
    on their own (``_read_sources``). Where one of the last four fails, it is read again
    through each of its threads (``_through_threads``), which answer for a
    process whose leader thread has exited. The kernel gates those four reads
    behind one check, and a process that refuses it can have a file of any slot
    open without showing it: whatever its name or its arguments say, it is the
    second value, and ``retire`` then holds every slot. Only a process proven
    twice to be one of a few the system vouches for is left out
    (``update_retire_proof``); a slot the arguments of any process name counts
    as used.
    """
    roots = {str(releases), str(releases.resolve())}
    names: dict[str, str] = {}
    unplaced: str | None = None
    holder = ""
    prove = proof.proofs(RETIRE_PROC)
    proven: list[tuple[Path, tuple[object, ...]]] = []
    named = [re.compile(re.escape(root + "/") + "(?:" + re.escape(RETIRING) + ")?(" + RELEASE_NAME.pattern + ")")
             for root in roots]

    def note(path: str) -> None:
        for root in roots:
            if path.startswith(root + "/"):
                name = path[len(root) + 1:].split("/", 1)[0]
                names.setdefault(name[len(RETIRING):] if name.startswith(RETIRING) else name, holder)

    def note_arguments(text: str) -> None:
        for pattern in named:
            for match in pattern.finditer(text):
                names.setdefault(match.group(1), holder)
        for piece in re.split(r"[\s:=,;'\"]+", text):
            if piece.startswith("/"):
                try:
                    note(str(Path(piece).resolve()))  # a slot named through a symlink
                except (OSError, RuntimeError, ValueError):
                    pass

    def alive(process: Path) -> bool:
        try:
            process.stat()
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return True

    for process in RETIRE_PROC.iterdir():
        if not process.name.isdigit():
            continue
        owner_unknown = False
        try:
            st = process.stat()
        except FileNotFoundError:
            continue
        except OSError:
            owner_unknown = True  # its threads may still say what it holds
        if not owner_unknown and st.st_uid != os.geteuid():
            continue
        holder = _described(process)
        try:  # an interpreter closes its script once read, so only its arguments still name the slot
            note_arguments(_arguments(process))
        except OSError:
            if alive(process):
                unplaced = unplaced or holder
        if not _read_sources(process, note) and not owner_unknown:
            continue
        placed = _through_threads(process, note, alive)
        if placed == "placed" or not alive(process):
            continue
        evidence = prove(int(process.name)) if placed == "gated" and not owner_unknown else None
        if evidence is None:
            if unplaced is None:
                time.sleep(SETTLE_S)
                if _through_threads(process, note, alive) != "placed" and alive(process):
                    unplaced = holder
            continue
        proven.append((process, evidence))
    again = proof.proofs(RETIRE_PROC)
    for process, evidence in proven:
        if again(int(process.name)) != evidence and alive(process):
            unplaced = unplaced or _described(process)
    return names, unplaced


def remove_tree(path: Path) -> int:
    """Remove a renamed slot whole, read-only folders inside included; return the bytes it held."""
    size = 0
    if path.lstat().st_mode & 0o700 != 0o700:
        path.chmod(0o700)
    for current, folders, files in os.walk(path):
        for name in folders:
            folder = Path(current) / name
            if not folder.is_symlink() and folder.lstat().st_mode & 0o700 != 0o700:
                folder.chmod(0o700)
        size += sum((Path(current) / name).lstat().st_size for name in files)
    shutil.rmtree(path)
    return size


def retire(base: Path, token: str, prior: dict, still_finalized: Callable[[], None]) -> None:
    """Remove the release slots this host can prove dead, printing each one, then a closing count.

    It keeps the slot of the finalized update and the slot the update replaced,
    compared by real path, so a rollback still has it. It removes only a slot
    named like one, owned, not a symlink, whose own transaction is over and
    which no process of this user still uses; every other folder stays. Each
    slot is first renamed out of the slot pattern, then removed, so a stop
    halfway leaves nothing that looks like a slot; the next run removes such
    leftovers first. ``still_finalized`` and the process scan run again right
    before each rename and each removal, and a doubt about the installation or
    about any process ends the removals. None starts after ``RETIRE_BUDGET_S``
    either, nor after a line fails to reach the caller. Each reason a slot was
    held for is printed once, before the closing count.
    """
    releases = base / "releases"
    root = releases.resolve()
    keep = {root / token}
    # Every folder the kept slot, the old link or the old Worker's source path lies in.
    linked = prior["live"]["target"] if prior["live"]["kind"] == "symlink" else ""
    for named in (f"releases/{token}/site", linked, prior.get("site", "")):
        parts = Path(os.path.join(base, named)).resolve().parts if named else ()
        if len(parts) > len(root.parts) and parts[:len(root.parts)] == root.parts:
            keep.add(root / parts[len(root.parts)])
    installation.checked(releases, directory=True)
    deadline, removed, failed, held = time.monotonic() + RETIRE_BUDGET_S, 0, 0, 0
    reasons: dict[str, None] = {}
    ended = ""  # what holds every slot that is left
    used: dict[str, str] = {}

    def held_by(name: str) -> str:
        """What this slot has to stay for now; empty when nothing uses it or can use it unseen."""
        nonlocal ended, used
        if not ended and time.monotonic() > deadline:
            ended = "time"
        if not ended:
            try:
                still_finalized()
            except (OSError, ValueError, subprocess.SubprocessError):
                ended = "changed"
        if not ended and not os.path.exists(RETIRE_PROC / "1"):
            ended = "unseen"  # hidepid leaves out the very processes that refuse inspection
        if not ended:
            used, unplaced = _scan_slots_in_use(releases)
            ended = f"hidden {unplaced}" if unplaced else ""
        reason = ended or (f"used {used[name]}" if name in used else "")
        if not reason and time.monotonic() > deadline:  # the reads above can take seconds
            reason = ended = "time"
        return reason

    for entry in sorted(releases.iterdir(), key=lambda entry: (not entry.name.startswith(RETIRING), entry.name)):
        name = entry.name[len(RETIRING):] if entry.name.startswith(RETIRING) else entry.name
        leftover = name != entry.name
        renamed = releases / (RETIRING + name)
        # A leftover is kept too when a kept path leads into it, or names the slot it was.
        if not RELEASE_NAME.fullmatch(name) or entry.resolve() in keep or root / name in keep:
            continue
        try:
            installation.checked(entry, directory=True)
            if not leftover and not settled_slot(base, name):
                continue
        except (OSError, ValueError):
            continue
        reason = held_by(name)
        if not reason and not leftover and os.path.lexists(renamed):
            reason = "leftover"  # a rename would replace it, or fail
        elif not reason and not leftover:
            try:
                os.rename(entry, renamed)
                reason = held_by(name)
                if reason:
                    os.rename(renamed, entry)
            except OSError:
                failed += 1
                reasons["failed"] = None
                continue
        if reason:
            held += 1  # the next update tries again
            reasons[reason] = None
            continue
        try:
            size = remove_tree(renamed)
        except OSError:
            failed += 1
            reasons["failed"] = None
            continue
        removed += 1
        if not say(f"REMOVED {name} {size}"):
            break  # the caller is gone: start no further removal
    if removed:
        installation.sync(releases)
    for reason in reasons:
        say(f"HELD {reason}")
    say(f"RETIRED {removed} {failed} {held}")


def say(line: str) -> bool:
    """Print one line at once; False when the caller no longer reads it."""
    try:
        print(line, flush=True)
    except OSError:
        return False
    return True


def retire_installation(request: dict) -> None:
    """The retire operation: finalize's own check again, under the same locks, then ``retire``, which repeats it."""
    base = Path.home() / ".local/share/dgx-monarch"
    unit = Path.home() / ".config/systemd/user/dgxm-worker.service"
    live = base / "src"
    token = request["token"]
    if request.get("operation") != "retire" or not re.fullmatch(r"u-[0-9a-f]{12}-[0-9a-f]{16}", token):
        raise ValueError("invalid retire request")
    new = base64.b64decode(request["unit"], validate=True)
    target = str(base / "releases" / token / "site")
    journal = base / "transactions" / token

    def still_finalized() -> None:
        recorded = json.loads(installation.read(journal / "installation.json"))
        if (installation.read(journal / "finalized") != b"FINALIZED\n" or recorded != {**request, "operation": "activate"}
                or installation.read(unit) != new or installation.link_state(live) != {"kind": "symlink", "target": target}):
            raise ValueError("the release to keep is not the finalized one")
        source = running_source(unit)
        if source is not None and Path(source).resolve() != Path(target).resolve():
            raise ValueError("the running Worker imports from another source")

    still_finalized()
    retire(base, token, request["prior"], still_finalized)
