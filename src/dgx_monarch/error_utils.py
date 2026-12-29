"""Exception diagnostics that never raise, and cancellation-first error composition."""
from __future__ import annotations

from typing import Any, NoReturn

_NO_NOTE_DETAIL = object()


def failure_summary(exc: BaseException) -> str:
    try:
        return repr(exc)
    except BaseException:
        return f"<{type(exc).__name__}>"


def failure_text(exc: BaseException) -> str:
    """Return exception text without letting diagnostics execute control flow."""
    try:
        return str(exc)
    except BaseException:
        return f"<{type(exc).__name__}>"


def is_device_memory_shortage(exc: BaseException) -> bool:
    """Whether ``exc`` is a device allocation that found too little memory.

    The allocator's own ``OutOfMemoryError`` (torch's, by class, whatever its
    text), or a runtime error whose text names CUDA's out-of-memory error or the
    driver's ``NV_ERR_NO_MEMORY``, as a shortage CUDA reports as an error (an
    ``AcceleratorError`` on unified memory) does. A shortage leaves the CUDA
    context serviceable, unlike a sticky device fault.
    """
    if not isinstance(exc, RuntimeError):
        return False
    if any(cls.__name__ == "OutOfMemoryError" for cls in type(exc).__mro__):
        return True
    text = failure_text(exc)
    return "NV_ERR_NO_MEMORY" in text or "out of memory" in text.lower()


def exception_chain(
    exc: BaseException,
    *,
    opaque: type[BaseException] | tuple[type[BaseException], ...] = (),
    depth: int = 8,
) -> list[BaseException]:
    """``exc`` and the exceptions chained behind it, nearest first, each once.

    Both ``__cause__`` and ``__context__`` count: ``raise ... from None`` hides
    the context from tracebacks but keeps it, and a wrapper raised ``from`` a
    failure puts that failure's own links one step further back. The walk goes
    at most ``depth`` links behind ``exc``, visits each exception once, so a
    cyclic chain ends, and never looks behind an ``opaque`` exception. It reads
    no exception text and never raises.
    """
    chain: list[BaseException] = []
    seen: set[int] = set()
    level = [exc]
    for _ in range(depth + 1):
        following: list[BaseException] = []
        for current in level:
            if id(current) in seen:
                continue
            seen.add(id(current))
            chain.append(current)
            try:
                if not isinstance(current, opaque):
                    following += [link for link in (current.__cause__, current.__context__)
                                  if isinstance(link, BaseException)]
            except BaseException:
                pass
        level = following
    return chain


def safe_call(method: Any, *args: Any) -> None:
    try:
        method(*args)
    except BaseException:
        pass


def safe_note(
    primary: BaseException,
    label: str,
    detail: Any = _NO_NOTE_DETAIL,
) -> None:
    """Attach an exact note or labelled detail without raising."""
    try:
        note = label if detail is _NO_NOTE_DETAIL else f"{label}: {detail!r}"
        primary.add_note(note)
    except BaseException:
        pass


def prefer_error(
    current: BaseException | None, candidate: BaseException, label: str,
) -> BaseException:
    """Prefer cancellation while preserving every lesser failure as a note."""
    if current is None:
        return candidate
    if isinstance(current, Exception) and not isinstance(candidate, Exception):
        safe_note(candidate, label, current)
        return candidate
    if current is not candidate:
        safe_note(current, label, candidate)
    return current


def reconcile_error(
    current: BaseException | None, candidate: BaseException, label: str,
) -> tuple[BaseException, BaseException | None]:
    strongest = prefer_error(current, candidate, label)
    cause = current if strongest is candidate else candidate
    return strongest, cause


def raise_with_distinct_cause(
    strongest: BaseException, cause: BaseException | None,
) -> NoReturn:
    """Raise an exact winner without ever self-linking reused exceptions.

    Without a second error the winner keeps the cause it already names, so the log still
    shows what led to it.
    """
    if cause is None or strongest is cause:
        raise strongest
    raise strongest from cause
