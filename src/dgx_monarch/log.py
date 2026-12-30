"""Logging for driver and actors.

Actor-side logs stream to the driver through Monarch's native log forwarding
and land in the normal comfy log; the host tag makes cross-host interleaving
readable (DESIGN.md §5.8).
"""
import logging
import re
import socket
import sys

_FORMAT = "[dgx-monarch %(hosttag)s] %(levelname)s %(message)s"
# A file name's ending, where the name stops: no folder, longer name or second ending follows it.
_FILE_END = r"\.(?i:safetensors|sft|gguf|ckpt|pth?|bin|json|pyc?|cpp|so(?:\.\d+)*)(?![\w/-]|\.\w)"
# What a folder's name may hold: a colon or a quote ends the path, but not the apostrophe of a possessive.
_IN_NAME = r"(?:[^\n/:'\"]|(?<=\w)'(?=s\b))"
_FOLDER = rf"(?!\s){_IN_NAME}*(?<![\s(\[{{<,;=])/"
_FOLDERS = re.compile(rf"(?<![\w./])/(?![\s/])(?:(?:{_FOLDER})*?(?={_IN_NAME}*?{_FILE_END})|(?:{_FOLDER})+)")


class SilentInLogs:
    """Mixin for an exception that is no fault once the driver is exiting: a record
    that carries one as an object is not logged then.

    ``driver_exit.DriverExitingError`` carries it, and only ``driver_exit``
    raises that, only once the exit has begun. A new call it did not send to the
    Workers is no failure, so a handler that catches the error and logs it as an
    argument or as the record's exception (itself or as an explicit cause; a
    warning that an unload or a status poll failed) prints nothing, and neither
    does one that logs its text: a message that names it (``driver_exit.TEXT_MARKS``:
    the class name, or the sentence every exit refusal opens with) is dropped
    too. Only the message is read, never a traceback, so a different error
    logged with its traceback still prints. The filter also reads the exit flag,
    so before the exit it drops no record at all.
    """


def _reports_silent(record: logging.LogRecord) -> bool:
    """Whether the record's arguments or exception carry a ``SilentInLogs``, as itself or
    as an explicit cause (``raise ... from``), or its message names the exit's refusal.
    An error raised while one was being handled, linked only by ``__context__``, is
    another failure and is kept, and so is its traceback text."""
    args = record.args
    values = list(args.values()) if isinstance(args, dict) else list(args or ())
    if record.exc_info:
        values.append(record.exc_info[1])
    for value in values:
        for _ in range(8):  # a cause chain is short; a cycle must not spin
            if not isinstance(value, BaseException):
                break
            if isinstance(value, SilentInLogs):
                return True
            value = value.__cause__
    return _names_the_refusal(record)


def _names_the_refusal(record: logging.LogRecord) -> bool:
    """Whether the record's message, as formatted (not its traceback), names the exit's refusal."""
    marks = getattr(sys.modules.get("dgx_monarch.driver_exit"), "TEXT_MARKS", ())
    try:
        message = record.getMessage()
    except Exception:  # a record whose arguments do not format is kept, as logging keeps it
        return False
    return any(mark in message for mark in marks)


def _driver_exiting() -> bool:
    """Whether the driver's exit has begun; read through sys.modules, since driver_exit imports this module."""
    module = sys.modules.get("dgx_monarch.driver_exit")
    return bool(module is not None and module.exiting())


def _from_quiet_thread(record: logging.LogRecord) -> bool:
    """Whether ``driver_exit`` marks the record's thread quiet at exit (its ``quiet_thread``)."""
    check = getattr(sys.modules.get("dgx_monarch.driver_exit"), "quiet_thread", None)
    return bool(check is not None and check(record))


def _reports_no_silent(record: logging.LogRecord) -> bool:
    """The logger filter: keep every record, but, once the driver is exiting, one that
    reports a ``SilentInLogs`` or comes from a thread the exit made quiet (the reconcile's,
    or one inside ``driver_exit.quiet_at_exit``). Before the exit, nothing is dropped."""
    return not (_driver_exiting() and (_from_quiet_thread(record) or _reports_silent(record)))


class _HostTag(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self.tag = socket.gethostname()

    def filter(self, record: logging.LogRecord) -> bool:
        record.hosttag = self.tag
        return True


def without_folders(text: str) -> str:
    """``text`` with each full path in it cut to its last name, for a line a user may report.

    Folder names may hold spaces, commas and brackets, so the text alone does
    not always say where a path ends. It ends at the first name with a known
    file ending, and every word after that stays. A path with no such name is
    cut to its last slash, which also takes the words before a later slash on
    the line: a lost word is better than a folder shown. Two cases still show
    folders. A folder whose own name ends like a file before a space, a comma
    or a bracket (``/srv/old.bin files/vae/a.bin``) reads as that file, and
    the rest of the path as words after it. A colon or a quote in a folder's
    name ends the path there: ``/srv/a:b/vae/x.bin`` leaves ``a:b/vae/x.bin``.
    """
    return _FOLDERS.sub("", text)


def get_logger(name: str = "dgx_monarch") -> logging.Logger:
    logger = logging.getLogger(name)
    if not getattr(logger, "_dgxm_configured", False):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler.addFilter(_HostTag())
        logger.addHandler(handler)
        logger.addFilter(_reports_no_silent)  # on the logger: before every handler, a test's too
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger._dgxm_configured = True  # type: ignore[attr-defined]
    return logger
