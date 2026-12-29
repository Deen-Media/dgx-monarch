"""Run a verified update under the update lock and publish its receipt."""
from __future__ import annotations

import os
import sys
from contextlib import suppress
from pathlib import Path

from .operator_receipt import uncertain_receipt_note, write_receipt
from .receipt_preflight import check_receipt_destination
from .update_lock import UpdateLock, UpdateLockUnavailable
from .update_receipt import attach_interrupted_result, interrupted_result
from .update_transaction import UpdateOps, UpdateRequest, UpdateResult, execute_verified_update


def _outcome(result: UpdateResult) -> str:
    """The update's message, behind its code unless it succeeded: TROUBLESHOOTING entry 118 sorts its cases by code."""
    return result.message if result.succeeded else f"{result.code}: {result.message}"


def _unpublished(exc: BaseException) -> str:
    # A write that failed after the receipt was published may have left it on disk.
    return uncertain_receipt_note(exc) or f"receipt publication failed: {type(exc).__name__}"


def _settle_interrupted(result: UpdateResult, receipt_path: str | os.PathLike[str] | None) -> None:
    """Say how an interrupted update ended and where its receipt is; no fault here replaces the interrupt."""
    with suppress(Exception):
        print(_outcome(result), file=sys.stderr)
    try:
        receipt = f"receipt: {write_receipt(result.receipt, receipt_path)}"
    except BaseException as exc:
        receipt = _unpublished(exc)
    with suppress(Exception):
        print(receipt, file=sys.stderr)


def run_serialized_update(
    *,
    repo: Path,
    request: UpdateRequest,
    ops: UpdateOps,
    receipt_path: str | os.PathLike[str] | None,
) -> int:
    # The --receipt check runs here, before the lock and the update. Checked only
    # at write time, a relative, nameless, occupied or unwritable path would fail
    # after the update had run on every host, with no receipt and exit 1.
    if receipt_path is not None:
        try:
            check_receipt_destination(receipt_path)
        except (TypeError, ValueError, OSError) as exc:
            print(f"error: --receipt: {exc}", file=sys.stderr)
            return 2
    try:
        lock = UpdateLock(repo)
        lock.__enter__()
    except (OSError, UpdateLockUnavailable) as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        try:
            result = execute_verified_update(request, ops)
        except BaseException as exc:
            ended = interrupted_result(exc)
            if ended is not None:
                _settle_interrupted(ended, receipt_path)
            raise
        try:
            published = write_receipt(result.receipt, receipt_path)
        except (OSError, TypeError, ValueError) as exc:
            print(f"{_outcome(result).removesuffix('.')}; {_unpublished(exc)}", file=sys.stderr)
            return 1
        except BaseException as exc:
            # An interrupted write takes its own file away again, so the receipt is written once more.
            attach_interrupted_result(exc, result)
            _settle_interrupted(result, receipt_path)
            raise
        stream = sys.stdout if result.succeeded else sys.stderr
        print(_outcome(result), file=stream)
        print(f"receipt: {published}", file=stream)
        return result.exit_code
    finally:
        lock.__exit__(None, None, None)
