"""The program the receiving rsync starts under, run as setup runs it: held lock, own transaction, own slot."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from dgx_monarch.cli import setup_services_scripts as scripts
from dgx_monarch.cli.setup_services_rsync_lock import locked_exec_source

TOKEN = "s-" + "a" * 16
DIGEST = "d" * 64
TRANSACTION = f".local/state/dgx-monarch/setup/{TOKEN}-1"
SLOT = scripts.release_rel(TOKEN, 1)
# Stands for rsync: says that it ran, and whether another process can take the lock meanwhile.
COPY = """import fcntl,os,pathlib,sys
fd=os.open(pathlib.Path.home()/sys.argv[1]/'mutation.lock',os.O_RDWR)
try: fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB); print('free',*sys.argv[2:])
except BlockingIOError: print('held',*sys.argv[2:])
"""


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """A home folder with a slot that setup's own reservation program made."""
    root = tmp_path / "home"
    root.mkdir(mode=0o700)
    reserved = subprocess.run(
        ["bash", "-s"], input=scripts.build_reserve_script(sys.executable, TOKEN, 1, DIGEST),
        text=True, capture_output=True, env=dict(os.environ, HOME=str(root)), timeout=40,
    )
    assert reserved.stdout.strip() == "RESERVED", reserved.stderr
    return root


def command(token: str = TOKEN, ordinal: str = "1", digest: str = DIGEST) -> list[str]:
    return [sys.executable, "-I", "-S", "-B", "-c", locked_exec_source(), TRANSACTION, SLOT, token, ordinal, digest,
            sys.executable, "-c", COPY, TRANSACTION, "--server", "a b"]


def run(home: Path, argv: list[str]) -> tuple[int, str]:
    done = subprocess.run(argv, text=True, capture_output=True, env=dict(os.environ, HOME=str(home)), timeout=40)
    return done.returncode, done.stdout.strip()


def rewrite(path: Path, **changed: object) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="ascii")), **changed}), encoding="ascii")


def test_the_copy_runs_with_its_arguments_while_the_lock_is_held(home: Path) -> None:
    assert run(home, command()) == (0, "held --server a b")


@pytest.mark.parametrize("other", [{"token": "s-" + "b" * 16}, {"ordinal": "2"}, {"digest": "e" * 64}])
def test_another_runs_reservation_starts_no_copy(home: Path, other: dict[str, str]) -> None:
    assert run(home, command(**other)) == (92, "")


@pytest.mark.parametrize("field", ["txn_dev", "txn_ino", "lock_dev", "lock_ino"])
def test_a_reservation_of_another_folder_or_lock_starts_no_copy(home: Path, field: str) -> None:
    rewrite(home / TRANSACTION / "reservation.json", **{field: 1})
    assert run(home, command()) == (92, "")


@pytest.mark.parametrize("field", ["schema", "token", "ordinal", "source_manifest", "txn_dev", "txn_ino",
                                   "slot_dev", "slot_ino", "site_dev", "site_ino"])
def test_a_slot_marked_for_something_else_starts_no_copy(home: Path, field: str) -> None:
    rewrite(home / SLOT / "setup.json", **{field: 0})
    assert run(home, command()) == (93, "")


def test_a_closed_transaction_starts_no_copy(home: Path) -> None:
    (home / TRANSACTION / "closed.json").write_text("{}", encoding="ascii")
    assert run(home, command()) == (93, "")


@pytest.mark.parametrize("name", ["reservation.json", "mutation.lock"])
def test_a_linked_record_starts_no_copy(home: Path, name: str) -> None:
    path = home / TRANSACTION / name
    path.rename(path.with_name("elsewhere"))
    path.symlink_to("elsewhere")
    code, output = run(home, command())
    assert code != 0 and output == ""


@pytest.mark.parametrize(("change", "expected"), [("nothing", (0, "held --server a b")), ("slot", (93, "")),
                                                  ("closed", (93, ""))])
def test_the_program_waits_for_the_lock_and_checks_again_once_it_has_it(
    home: Path, change: str, expected: tuple[int, str],
) -> None:
    descriptor = os.open(home / TRANSACTION / "mutation.lock", os.O_RDWR)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        waiting = subprocess.Popen(command(), text=True, stdout=subprocess.PIPE, env=dict(os.environ, HOME=str(home)))
        deadline = time.monotonic() + 20
        while not any({"->", str(waiting.pid)} <= set(row.split())
                      for row in Path("/proc/locks").read_text(encoding="ascii").splitlines()):
            assert waiting.poll() is None and time.monotonic() < deadline, "the program did not wait for the lock"
            time.sleep(0.02)
        if change == "slot":
            slot = home / SLOT
            slot.rename(slot.with_name("moved"))
            (slot / "site").mkdir(parents=True)
            (slot / "setup.json").write_bytes((slot.with_name("moved") / "setup.json").read_bytes())
        elif change == "closed":
            (home / TRANSACTION / "closed.json").write_text("{}", encoding="ascii")
    finally:
        os.close(descriptor)
    output, _ = waiting.communicate(timeout=20)
    assert (waiting.returncode, output.strip()) == expected
