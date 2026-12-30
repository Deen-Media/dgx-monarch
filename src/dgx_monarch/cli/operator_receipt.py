"""Versioned operator receipts containing only validated result fields.

Never include raw commands, paths, environments or exceptions.
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, TypeAlias, cast

from .receipt_files import NO_HARD_LINKS, publish_exclusive
from .receipt_files import entry_matches as _entry_matches
from .receipt_files import private_parent as _private_parent
from .receipt_files import same_parent_fd as _same_parent_fd
from .receipt_files import unlink_owned as _unlink_owned
from .receipt_sanitize import sanitize_note

ReceiptOperation: TypeAlias = Literal["setup", "doctor_repair", "update", "cluster_smoke"]
ReceiptStatus: TypeAlias = Literal["planned", "succeeded", "failed", "partial"]
ReceiptStepStatus: TypeAlias = Literal[
    "planned", "succeeded", "failed", "partial", "unknown"
]

SCHEMA_NAME: Final = "dgx-monarch.operator-receipt"
SCHEMA_VERSION: Final = 2
OPERATIONS: Final = frozenset({"setup", "doctor_repair", "update", "cluster_smoke"})
TERMINAL_STATUSES: Final = frozenset(
    {"planned", "succeeded", "failed", "partial"}
)
STEP_STATUSES: Final = frozenset(
    {"planned", "succeeded", "failed", "partial", "unknown"}
)
_V1_STEP_STATUSES: Final = TERMINAL_STATUSES
# The two wall times are printed as read, so with this note the end may precede the start.
CLOCK_SET_BACK_NOTE: Final = ("the system clock was set back during this run, so started_at and finished_at do not "
                              "show how long it took; duration_ms does")
_CLOCK_SLACK: Final = timedelta(seconds=1)

_SAFE_NAME = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
_TARGET_HASH = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_SOURCE_HASH = re.compile(r"[0-9a-f]{64}")
_TOP_LEVEL_KEYS = frozenset(
    "schema schema_version operation status started_at finished_at duration_ms selection steps summary notes".split()
)
_SELECTION_KEYS = frozenset({"profile", "target", "source_hashes"})
_STEP_KEYS = frozenset({"name", "status", "counts", "notes"})
_SUMMARY_KEYS = frozenset({"total_steps", "step_counts"})


def _typed_operation(value: object) -> ReceiptOperation:
    if not isinstance(value, str) or value not in OPERATIONS:
        raise ValueError(f"unsupported receipt operation {value!r}")
    return cast(ReceiptOperation, value)


def _typed_status(value: object) -> ReceiptStatus:
    if not isinstance(value, str) or value not in TERMINAL_STATUSES:
        raise ValueError(f"unsupported receipt status {value!r}")
    return cast(ReceiptStatus, value)


def _typed_step_status(
    value: object, *, schema_version: int = SCHEMA_VERSION
) -> ReceiptStepStatus:
    supported = _V1_STEP_STATUSES if schema_version == 1 else STEP_STATUSES
    if not isinstance(value, str) or value not in supported:
        raise ValueError(f"unsupported receipt step status {value!r}")
    return cast(ReceiptStepStatus, value)


def _safe_name(value: object, field: str) -> str:
    if not isinstance(value, str) or _SAFE_NAME.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase identifier of at most 64 characters")
    return value


def _hash(value: object, field: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ValueError(f"{field} must be a canonical lowercase hexadecimal hash")
    return value


def _safe_notes(values: Sequence[str] | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, (str, bytes)):
        raise TypeError("receipt notes must be a sequence of strings")
    return [sanitize_note(value) for value in values]


def _safe_counts(values: Mapping[str, int] | None) -> dict[str, int]:
    if values is None:
        return {}
    result: dict[str, int] = {}
    for key, value in values.items():
        name = _safe_name(key, "count name")
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**63:
            raise ValueError(f"count {name!r} must be a non-negative integer")
        result[name] = value
    return dict(sorted(result.items()))


def _utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} must be a timezone-aware datetime")
    return value.astimezone(UTC)


def _utc_text(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _parse_utc(value: object, field: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError(f"{field} must be a canonical UTC timestamp")
    try:
        parsed = datetime.fromisoformat(f"{value[:-1]}+00:00")
    except ValueError as exc:
        raise ValueError(f"{field} must be a canonical UTC timestamp") from exc
    parsed = _utc(parsed, field)
    if _utc_text(parsed) != value:
        raise ValueError(f"{field} must use six fractional UTC digits")
    return parsed


def _selection(profile: str | None, target: str | None,
               source_hashes: Mapping[str, str] | None) -> dict[str, object]:
    safe_profile = None if profile is None else _safe_name(profile, "profile")
    safe_target = None if target is None else _hash(target, "target", _TARGET_HASH)
    safe_sources: dict[str, str] = {}
    for key, value in (source_hashes or {}).items():
        safe_sources[_safe_name(key, "source hash name")] = _hash(value, f"source hash {key!r}", _SOURCE_HASH)
    return {"profile": safe_profile, "target": safe_target,
            "source_hashes": dict(sorted(safe_sources.items()))}


class OperatorReceiptBuilder:
    """Incrementally build one immutable, validated operator receipt."""
    def __init__(
        self, operation: ReceiptOperation, *,
        profile: str | None = None,
        target: str | None = None,
        source_hashes: Mapping[str, str] | None = None,
        clock: Callable[[], datetime] | None = None,
        timer: Callable[[], float] | None = None,
    ) -> None:
        self._operation = _typed_operation(operation)
        self._selection = _selection(profile, target, source_hashes)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._timer = timer or time.monotonic
        self._started_at = _utc(self._clock(), "receipt start")
        self._started_tick = self._tick("receipt start")
        self._steps: list[dict[str, object]] = []
        self._finished = False

    def _tick(self, field: str) -> float:
        value = self._timer()
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{field} timer must be finite")
        return float(value)

    def add_step(self, name: str, status: ReceiptStepStatus, *,
                 counts: Mapping[str, int] | None = None,
                 notes: Sequence[str] | None = None) -> None:
        if self._finished:
            raise RuntimeError("cannot add a step to a finished receipt")
        self._steps.append({
            "name": _safe_name(name, "step name"),
            "status": _typed_step_status(status),
            "counts": _safe_counts(counts),
            "notes": _safe_notes(notes),
        })

    def finish(self, status: ReceiptStatus, *,
               notes: Sequence[str] | None = None) -> dict[str, object]:
        if self._finished:
            raise RuntimeError("receipt was already finished")
        # The timer says how long it took. A wall clock that was set back during the
        # run must not cost a finished operation its receipt, which then says so.
        elapsed = max(self._tick("receipt finish") - self._started_tick, 0.0)
        finished_at = _utc(self._clock(), "receipt finish")
        final_notes = _safe_notes(notes)
        passed = finished_at - self._started_at
        if passed < timedelta(0) or passed < timedelta(seconds=elapsed) - _CLOCK_SLACK:
            final_notes.append(CLOCK_SET_BACK_NOTE)
        self._finished = True
        step_counts = dict.fromkeys(sorted(STEP_STATUSES), 0)
        for step in self._steps:
            step_counts[cast(str, step["status"])] += 1
        receipt: dict[str, object] = {
            "schema": SCHEMA_NAME, "schema_version": SCHEMA_VERSION,
            "operation": self._operation, "status": _typed_status(status),
            "started_at": _utc_text(self._started_at),
            "finished_at": _utc_text(finished_at), "duration_ms": round(elapsed * 1000),
            "selection": dict(self._selection), "steps": [dict(step) for step in self._steps],
            "summary": {"total_steps": len(self._steps), "step_counts": step_counts},
            "notes": final_notes}
        return validate_receipt(receipt)


def validate_receipt(receipt: Mapping[str, object]) -> dict[str, object]:
    """Validate an exact schema and return a detached, canonicalizable copy."""
    if not isinstance(receipt, Mapping) or set(receipt) != _TOP_LEVEL_KEYS:
        raise ValueError("operator receipt has unknown or missing top-level fields")
    schema_version = receipt.get("schema_version")
    if (
        receipt.get("schema") != SCHEMA_NAME
        or isinstance(schema_version, bool)
        or schema_version not in (1, SCHEMA_VERSION)
    ):
        raise ValueError("operator receipt schema is unsupported")
    operation = _typed_operation(receipt.get("operation"))
    status = _typed_status(receipt.get("status"))
    started = _parse_utc(receipt.get("started_at"), "started_at")
    finished = _parse_utc(receipt.get("finished_at"), "finished_at")
    raw_notes = receipt.get("notes")
    if finished < started and not (isinstance(raw_notes, list) and CLOCK_SET_BACK_NOTE in raw_notes):
        raise ValueError("operator receipt finish precedes its start")
    duration = receipt.get("duration_ms")
    if isinstance(duration, bool) or not isinstance(duration, int) or not 0 <= duration < 2**63:
        raise ValueError("operator receipt duration_ms must be a non-negative integer")
    raw_selection = receipt.get("selection")
    if not isinstance(raw_selection, Mapping) or set(raw_selection) != _SELECTION_KEYS:
        raise ValueError("operator receipt selection has unknown or missing fields")
    raw_sources = raw_selection.get("source_hashes")
    if not isinstance(raw_sources, Mapping):
        raise ValueError("operator receipt source_hashes must be an object")
    selection = _selection(cast(str | None, raw_selection.get("profile")),
                           cast(str | None, raw_selection.get("target")),
                           cast(Mapping[str, str], raw_sources))
    raw_steps = receipt.get("steps")
    if not isinstance(raw_steps, list) or len(raw_steps) > 256:
        raise ValueError("operator receipt steps must be a list of at most 256 entries")
    steps: list[dict[str, object]] = []
    step_statuses = _V1_STEP_STATUSES if schema_version == 1 else STEP_STATUSES
    actual_counts = dict.fromkeys(sorted(step_statuses), 0)
    for raw_step in raw_steps:
        if not isinstance(raw_step, Mapping) or set(raw_step) != _STEP_KEYS:
            raise ValueError("operator receipt step has unknown or missing fields")
        step_notes = raw_step.get("notes")
        if not isinstance(step_notes, list):
            raise ValueError("operator receipt step notes must be a list")
        notes = _safe_notes(cast(Sequence[str], step_notes))
        if notes != step_notes:
            raise ValueError("operator receipt contains an unsanitized step note")
        raw_counts = raw_step.get("counts")
        if not isinstance(raw_counts, Mapping):
            raise ValueError("operator receipt step counts must be an object")
        step_status = _typed_step_status(
            raw_step.get("status"), schema_version=cast(int, schema_version)
        )
        actual_counts[step_status] += 1
        steps.append({
            "name": _safe_name(raw_step.get("name"), "step name"),
            "status": step_status,
            "counts": _safe_counts(cast(Mapping[str, int], raw_counts)),
            "notes": notes,
        })
    raw_summary = receipt.get("summary")
    if not isinstance(raw_summary, Mapping) or set(raw_summary) != _SUMMARY_KEYS:
        raise ValueError("operator receipt summary has unknown or missing fields")
    if raw_summary.get("total_steps") != len(steps):
        raise ValueError("operator receipt total_steps disagrees with its steps")
    if raw_summary.get("step_counts") != actual_counts:
        raise ValueError("operator receipt step_counts disagree with its steps")
    if not isinstance(raw_notes, list):
        raise ValueError("operator receipt notes must be a list")
    notes = _safe_notes(cast(Sequence[str], raw_notes))
    if notes != raw_notes:
        raise ValueError("operator receipt contains an unsanitized note")
    return {"schema": SCHEMA_NAME, "schema_version": schema_version,
            "operation": operation, "status": status,
            "started_at": _utc_text(started), "finished_at": _utc_text(finished),
            "duration_ms": duration, "selection": selection, "steps": steps,
            "summary": {"total_steps": len(steps), "step_counts": actual_counts},
            "notes": notes}


def canonical_json(receipt: Mapping[str, object]) -> str:
    safe = validate_receipt(receipt)
    return json.dumps(safe, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False) + "\n"


def _state_root(state_home: str | os.PathLike[str] | None) -> Path:
    if state_home is None:
        configured = os.environ.get("XDG_STATE_HOME")
        root = Path(os.path.expanduser(configured)) if configured else Path.home() / ".local" / "state"
    else:
        root = Path(os.path.expanduser(state_home))
    if not root.is_absolute():
        raise ValueError("operator receipt state root must be absolute")
    return root


def default_receipt_path(receipt: Mapping[str, object], *,
                         state_home: str | os.PathLike[str] | None = None) -> Path:
    safe = validate_receipt(receipt)
    stamp = cast(str, safe["finished_at"]).replace("-", "").replace(":", "").replace(".", "")
    stamp = stamp.removesuffix("Z")
    operation = cast(str, safe["operation"])
    selection = cast(dict[str, object], safe["selection"])
    identity = selection.get("target")
    sources = cast(dict[str, str], selection["source_hashes"])
    if identity is None and sources:
        identity = sources[sorted(sources)[0]]
    suffix = str(identity)[:12] if identity is not None else "no-identity"
    return _state_root(state_home) / "dgx-monarch" / "receipts" / f"{stamp}-{operation}-{suffix}.json"


def receipt_destination(path: str | os.PathLike[str]) -> Path:
    """Refuse a relative or nameless receipt path; it needs no receipt to check."""
    destination = Path(os.path.expanduser(path))
    if not destination.is_absolute():
        raise ValueError("operator receipt path must be absolute")
    if not destination.name or destination.name in {".", ".."}:
        raise ValueError("operator receipt path needs a filename")
    return destination


_UNCERTAIN_ATTR = "_dgxm_receipt_publication_uncertain"
_UNCERTAIN_PATH_ATTR = "_dgxm_receipt_publication_path"


def _uncertain_publication_error(message: str, destination: Path) -> OSError:
    err = OSError(message)
    setattr(err, _UNCERTAIN_ATTR, True)
    setattr(err, _UNCERTAIN_PATH_ATTR, destination)
    return err


def publication_uncertain(exc: BaseException) -> bool:
    """Return True when write_receipt failed after publication reached disk or close failed."""
    return bool(getattr(exc, _UNCERTAIN_ATTR, False))


def uncertain_receipt_note(exc: BaseException) -> str | None:
    """What a command says for a receipt that may have reached disk, naming where; None for a plain failure."""
    if not publication_uncertain(exc):
        return None
    where = getattr(exc, _UNCERTAIN_PATH_ATTR, None) or "its path"
    return f"the receipt may be on disk at {where}; check it before you try again"


def publish_receipt(
    writer: Callable[..., Path], receipt: Mapping[str, object], path: Path | None, *, required: bool
) -> bool | None:
    """Publish through ``writer``: True when written, False when not, None when it may be on disk."""
    if path is None and not required:
        return False
    try:
        writer(receipt, path)
        return True
    except Exception as exc:
        return None if publication_uncertain(exc) else False


def receipt_failure(failure: str, written: bool | None) -> str:
    """``failure`` as a result code that also says what is true of its receipt, from ``publish_receipt``'s answer.

    A written receipt keeps the code; one that was not written adds
    ``_receipt_write_failed``, and one that may be on disk ``_receipt_write_unknown``.
    """
    if written:
        return failure
    return f"{failure}_receipt_write_{'failed' if written is False else 'unknown'}"


def write_receipt(receipt: Mapping[str, object], path: str | os.PathLike[str] | None = None,
                  *, state_home: str | os.PathLike[str] | None = None) -> Path:
    """Publish an immutable 0600 receipt without overwriting; fsync its file and directories."""
    safe = validate_receipt(receipt)
    destination = receipt_destination(default_receipt_path(safe, state_home=state_home) if path is None else path)
    payload = canonical_json(safe).encode("ascii")
    directory_fd = _private_parent(destination.parent)
    parent = os.fstat(directory_fd)
    parent_identity = parent.st_dev, parent.st_ino
    temporary_name: str | None = None
    file_identity: tuple[int, int] | None = None
    link_attempted = False
    published: list[tuple[int, int]] = []  # a final file created where link(2) is refused
    try:
        for _attempt in range(16):
            candidate = f".{destination.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            try:
                file_fd = os.open(candidate, flags, 0o600, dir_fd=directory_fd)
            except FileExistsError:
                continue
            temporary_name = candidate
            opened_file = os.fstat(file_fd)
            file_identity = opened_file.st_dev, opened_file.st_ino
            break
        else:
            raise FileExistsError("could not reserve an operator receipt temporary file")
        open_file_fd = file_fd
        try:
            os.fchmod(file_fd, 0o600)
            handle = os.fdopen(file_fd, "wb", closefd=True)
            open_file_fd = -1
            with handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            if open_file_fd >= 0:
                os.close(open_file_fd)
        if temporary_name is None or file_identity is None or not _entry_matches(
            directory_fd, temporary_name, file_identity
        ):
            raise OSError("operator receipt temporary identity changed")
        try:
            os.stat(destination.name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("operator receipt destination already exists")
        link_attempted = True
        try:
            os.link(temporary_name, destination.name, src_dir_fd=directory_fd,
                    dst_dir_fd=directory_fd, follow_symlinks=False)
        except OSError as exc:
            if exc.errno not in NO_HARD_LINKS:
                raise
            publish_exclusive(directory_fd, destination.name, payload, published)
        if not _unlink_owned(directory_fd, temporary_name, file_identity):
            raise OSError("operator receipt temporary identity changed")
        temporary_name = None
        os.fsync(directory_fd)
    except BaseException as primary_exc:
        cleanup_fd = directory_fd
        recovered_fd = -1
        try:
            os.fstat(cleanup_fd)
        except BaseException:
            try:
                recovered_fd = _same_parent_fd(destination.parent, parent_identity)
                cleanup_fd = recovered_fd
            except BaseException:
                pass
        if cleanup_fd >= 0 and file_identity is not None:
            removed = False
            owned = [(destination.name, identity) for identity in (file_identity, *published) if link_attempted]
            if temporary_name is not None:
                owned.append((temporary_name, file_identity))
            for name, identity in owned:
                try:
                    removed = _unlink_owned(cleanup_fd, name, identity) or removed
                except BaseException:
                    pass
            if removed:
                try:
                    os.fsync(cleanup_fd)
                except BaseException:
                    pass
        still_present = False
        if link_attempted and cleanup_fd >= 0 and file_identity is not None:
            for identity in (file_identity, *published):
                try:
                    if _entry_matches(cleanup_fd, destination.name, identity):
                        still_present = True
                        break
                except BaseException:
                    still_present = True
                    break
        elif link_attempted:
            still_present = True
        for descriptor in (recovered_fd, directory_fd):
            if descriptor >= 0:
                try:
                    os.close(descriptor)
                except BaseException:
                    pass
        if still_present:
            raise _uncertain_publication_error(
                "operator receipt publication outcome is uncertain after link attempt", destination
            ) from primary_exc
        raise
    # The receipt is published and durable: closing its folder can no longer
    # undo it, so a failed close reports uncertainty rather than absence.
    try:
        os.close(directory_fd)
    except OSError as exc:
        raise _uncertain_publication_error(
            f"operator receipt published, but directory close failed: {exc}", destination
        ) from exc
    return destination
