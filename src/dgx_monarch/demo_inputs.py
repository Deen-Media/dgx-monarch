"""Place the public templates' demo inputs in ComfyUI's input folder.

Each Load Image, Load Image Mask, Load Video and Load Audio node in a shipped
template names a file. ComfyUI ships only ``input/example.png``; the pack
ships every other name in ``example_workflows/input`` (tools/gen_demo_inputs.py
draws them). At pack import this copies each one the input folder lacks, so a
template opens and runs on a fresh install. It never creates the folder, and
never overwrites, replaces or follows a name already there, a file, a link or
a folder. It removes a copy it could not finish, and the part files a killed
start left more than an hour ago, and logs every name it placed. It raises
nothing of its own: a folder it cannot write gets one WARNING and the templates
name their files as before. A Ctrl+C waits until the file in hand is whole or
gone, then acts. Set ``DGXM_DEMO_INPUTS=off`` to place nothing.
"""
from __future__ import annotations

import os
import re
import secrets
import signal
import stat
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from .log import get_logger

log = get_logger(__name__)

SOURCE = Path(__file__).resolve().parents[2] / "example_workflows" / "input"
OFF_VALUES = frozenset({"0", "off", "false", "no"})
_TEMP_NAME = re.compile(r"\.dgxm-demo-[0-9]+-[0-9a-f]{16}\.tmp")
_TEMP_STALE_S = 3600.0


@contextmanager
def _interrupt_held() -> Iterator[None]:
    """Hold a Ctrl+C back while one demo file is made, then let it act.

    Python runs the handler as soon as the call that made the file returns, so
    no ``try`` around that call can promise the cleanup. The handler is swapped
    rather than SIGINT masked, because a mask covers one thread and the kernel
    may hand the signal to another. Only the main thread may set a handler, and
    only there does an interrupt raise; elsewhere this changes nothing.
    """
    before = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or before is None:
        yield
        return
    held: list[int] = []
    signal.signal(signal.SIGINT, lambda signum, _frame: held.append(signum))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)
        if held:
            signal.raise_signal(signal.SIGINT)


def _remove_stale_temps(target: Path) -> None:
    """Remove the part files a killed start left: our exact name, a plain file, over an hour old."""
    for path in target.glob(".dgxm-demo-*.tmp"):
        with suppress(OSError):
            info = path.lstat()
            if (_TEMP_NAME.fullmatch(path.name) and stat.S_ISREG(info.st_mode)
                    and time.time() - info.st_mtime > _TEMP_STALE_S):
                path.unlink()


def _write_exclusive(destination: Path, data: bytes) -> bool:
    """Create ``destination`` exclusively without replacing or following links.

    The fallback where ``os.link`` fails, as on exFAT and some network shares.
    Returns True when this call wrote ``destination``, or False when an entry
    already existed there. A write that fails removes its own file: it is told
    from a file another writer put there by its inode, which cannot be reused
    while this call holds it open. Three cases are not covered. A process killed
    during the write leaves a short file, which later starts take for the
    user's own; so does a file system that fails the check itself; and a writer
    that replaces the file between the check and the removal loses its file.
    A Ctrl+C is not among them: the caller holds it back (``_interrupt_held``).
    """
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(destination, flags, 0o666)
    except FileExistsError:
        return False
    try:
        with os.fdopen(os.dup(fd), "wb") as stream:  # its close can fail too; fd still holds the inode
            stream.write(data)
    except BaseException:
        with suppress(OSError):
            if os.path.samestat(os.fstat(fd), os.lstat(destination)):
                destination.unlink()
        raise
    finally:
        with suppress(OSError):  # the stream's own close has reported any write error
            os.close(fd)
    return True


def shipped() -> list[Path]:
    """The demo inputs this checkout ships, sorted by name.

    A link in the folder is left out: its target could be any file on the box,
    and ComfyUI serves its input folder over ``/view``.
    """
    if not SOURCE.is_dir():
        return []
    return sorted(path for path in SOURCE.iterdir()
                  if path.is_file() and not path.is_symlink() and not path.name.startswith("."))


def _comfy_input_dir() -> Path | None:
    try:
        import folder_paths  # ComfyUI's own module; absent outside a ComfyUI process
    except ImportError:
        return None
    return Path(folder_paths.get_input_directory())


def place_demo_inputs(input_dir: Path | None = None) -> list[str]:
    """Copy every shipped demo input ``input_dir`` lacks; return the names placed."""
    if os.environ.get("DGXM_DEMO_INPUTS", "").strip().lower() in OFF_VALUES:
        return []
    placed: list[str] = []
    target = input_dir
    try:  # nothing here may raise into ComfyUI's startup
        if target is None:
            target = _comfy_input_dir()
        if target is None:
            return []
        if not target.is_dir():  # ComfyUI makes its own input folder; a share not yet mounted stays empty
            raise NotADirectoryError("it is not a folder, and the pack never creates one")
        _remove_stale_temps(target)
        hardlinks = True
        for source in shipped():
            destination = target / source.name
            if os.path.lexists(destination):
                continue
            data = source.read_bytes()
            with _interrupt_held():  # the whole file: an interrupt in the cleanup would leave the temp
                if hardlinks:
                    temp = target / f".dgxm-demo-{os.getpid()}-{secrets.token_hex(8)}.tmp"
                    try:
                        handle = temp.open("xb")  # exclusive private temp: a racing writer cannot collide
                    except FileExistsError:
                        continue
                    linked = False
                    try:
                        with handle as stream:  # the close flushes the last bytes, so it sits inside the guard
                            stream.write(data)
                        try:
                            os.link(temp, destination)  # atomic no-replace publication
                            linked = True
                        except FileExistsError:
                            continue
                        except OSError:  # the errno for "no hard links here" differs by filesystem and server
                            hardlinks = False
                    finally:
                        temp.unlink(missing_ok=True)  # remove only our own temp copy
                    if not linked and not _write_exclusive(destination, data):
                        continue
                elif not _write_exclusive(destination, data):
                    continue
                placed.append(source.name)
    except Exception as exc:
        where = target if target is not None else "ComfyUI's input folder"
        if placed:
            log.warning("demo inputs: placed %d template demo file(s) in %s (%s), then stopped (%s); "
                        "the templates still name the rest, so supply your own",
                        len(placed), where, ", ".join(placed), exc)
        else:
            log.warning("demo inputs: could not place the templates' demo files in %s (%s); "
                        "the templates still name them, so supply your own", where, exc)
        return placed
    if placed:
        log.info("demo inputs: placed %d template demo file(s) in %s that it lacked "
                 "(files already there are never replaced): %s", len(placed), target, ", ".join(placed))
    return placed
